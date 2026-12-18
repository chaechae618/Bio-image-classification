"""How much can the evaluation protocol alone inflate accuracy on 100 images?

The X-ray images are lab data and are not in this repository, so this script
cannot re-score the real classifier. Instead it replays the three evaluation
protocols found in model/ on features that carry *no* information at all:
pure Gaussian noise with the real class balance (30 dangerous, 70 safe).

On such data an honest protocol cannot beat the majority rate (70%).
Anything above it comes from the protocol, not from the model.

Protocols
  A  binary script:   split 80/20, train, then score all 100 originals
  B  ensemble script: select features on all data, augment, split the
                      augmented set 75/25, score the 25% and the originals
  C  corrected:       repeated stratified 5-fold, feature selection and
                      augmentation inside each training fold only

Run:  python eval/leakage_demo.py   (numpy, scikit-learn)
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier

N_DANGER, N_SAFE = 30, 70          # label 0 = dangerous, 1 = safe (as in model/)
N_RAW_FEATURES, TOP_K = 30, 25     # the ensemble script keeps the top 25
REPEATS = 20


def make_noise_data(rng):
    X = rng.normal(size=(N_DANGER + N_SAFE, N_RAW_FEATURES))
    y = np.array([0] * N_DANGER + [1] * N_SAFE)
    return X, y


def select_top_k(X, y, seed):
    """Same recipe as feature_selection_and_analysis(): F 0.3, MI 0.3, RF 0.4."""
    f, _ = f_classif(X, y)
    mi = mutual_info_classif(X, y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=100, random_state=seed).fit(X, y)
    norm = lambda v: v / v.max() if v.max() > 0 else v
    score = 0.3 * norm(np.nan_to_num(f)) + 0.3 * norm(mi) + 0.4 * norm(rf.feature_importances_)
    return np.argsort(score)[-TOP_K:]


def augment(X, y, rng, factor=3):
    """Same recipe as augment_training_data(): jitter every dangerous case
    `factor` times (sigma 0.02) and a subset of safe cases once (sigma 0.01)."""
    Xs, ys, is_aug, src = [X], [y], [np.zeros(len(y), bool)], [np.arange(len(y))]
    danger = np.where(y == 0)[0]
    safe = np.where(y == 1)[0]
    for _ in range(factor):
        Xs.append(X[danger] + rng.normal(0, 0.02, X[danger].shape))
        ys.append(np.zeros(len(danger), int)); is_aug.append(np.ones(len(danger), bool)); src.append(danger)
    pick = rng.choice(safe, min(len(danger), len(safe) // 2), replace=False)
    Xs.append(X[pick] + rng.normal(0, 0.01, X[pick].shape))
    ys.append(np.ones(len(pick), int)); is_aug.append(np.ones(len(pick), bool)); src.append(pick)
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(is_aug), np.concatenate(src)


def ensemble(seed):
    """The three widths of EnsembleNeedleSafetyClassifier, averaged with equal weights."""
    sizes = [(128, 64, 32), (96, 48), (64, 32, 16, 8)]
    return [MLPClassifier(hidden_layer_sizes=s, max_iter=600, random_state=seed + i) for i, s in enumerate(sizes)]


def fit_predict(models, Xtr, ytr, Xte):
    proba = np.mean([m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for m in models], axis=0)
    return (proba > 0.5).astype(int)


def protocol_a(X, y, seed):
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    pred = fit_predict(ensemble(seed), Xtr, ytr, X)            # scored on all 100
    return accuracy_score(y, pred), f1_score(y, pred)


def protocol_b(X, y, seed, rng):
    cols = select_top_k(X, y, seed)                             # selection sees every label
    Xa, ya, is_aug, src = augment(X[:, cols], y, rng)
    idx = np.arange(len(ya))
    tr, va = train_test_split(idx, test_size=0.25, stratify=ya, random_state=seed)
    models = ensemble(seed)
    pred_va = fit_predict(models, Xa[tr], ya[tr], Xa[va])
    orig = np.where(~is_aug)[0]
    pred_orig = (np.mean([m.predict_proba(Xa[orig])[:, 1] for m in models], axis=0) > 0.5).astype(int)
    shared = np.isin(src[va], src[tr]).mean()                   # val rows whose source image is also in train
    return (accuracy_score(ya[va], pred_va), accuracy_score(ya[orig], pred_orig),
            f1_score(ya[orig], pred_orig), shared)


def protocol_c(X, y, seed, rng):
    preds = np.empty_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        cols = select_top_k(X[tr], y[tr], seed)
        Xa, ya, _, _ = augment(X[tr][:, cols], y[tr], rng)
        preds[te] = fit_predict(ensemble(seed), Xa, ya, X[te][:, cols])
    return accuracy_score(y, preds), f1_score(y, preds)


def main():
    rows = {"A": [], "B": [], "C": []}
    for r in range(REPEATS):
        rng = np.random.default_rng(r)
        X, y = make_noise_data(rng)
        rows["A"].append(protocol_a(X, y, r))
        rows["B"].append(protocol_b(X, y, r, rng))
        rows["C"].append(protocol_c(X, y, r, rng))
    A, B, C = (np.array(rows[k]) for k in "ABC")
    always_safe_f1 = f1_score([0] * N_DANGER + [1] * N_SAFE, [1] * (N_DANGER + N_SAFE))
    ms = lambda v: f"{v.mean() * 100:5.1f} +- {v.std() * 100:4.1f}"
    print(f"Features are pure noise. {REPEATS} repeats. Honest ceiling = majority rate 70.0%.")
    print(f"Always answering 'safe' gives accuracy 70.0% and F1(safe) {always_safe_f1:.3f}.\n")
    print(f"{'protocol':<58}{'accuracy %':>16}{'F1(safe) %':>16}")
    print(f"{'A  train on 80%, score all 100 originals':<58}{ms(A[:, 0]):>16}{ms(A[:, 1]):>16}")
    print(f"{'B  select+augment first, score the augmented 25% split':<58}{ms(B[:, 0]):>16}{'':>16}")
    print(f"{'B  same model, score the 100 originals':<58}{ms(B[:, 1]):>16}{ms(B[:, 2]):>16}")
    print(f"{'C  5-fold, selection and augmentation inside folds':<58}{ms(C[:, 0]):>16}{ms(C[:, 1]):>16}")
    print(f"\nIn B, {B[:, 3].mean() * 100:.0f}% of validation rows come from an image that also has a copy in training.")


if __name__ == "__main__":
    main()
