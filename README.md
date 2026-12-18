# Needle safety check on spinal X-ray images

A three-stage computer vision pipeline that looks at a C-arm X-ray from a spinal needle procedure and decides whether the needle has crossed a reference line.
The reference line is drawn in red by a clinician to mark the safe limit.
1. HSV thresholding and morphology find the red line.
2. A fine-tuned YOLOv8s finds the needle.
3. Twenty geometric features describing how the two relate feed an ensemble of three MLPs whose votes are blended with softmax weights.

On 100 annotated images (30 crossed, 70 safe), the portfolio reports **accuracy 87.25% and F1 0.88**.
The final internship slides report **94.1%**.
Re-checking the evaluation for this README showed that the scripts score their models partly on images they trained on.
A noise experiment shows how much that alone can add (see Evaluation).

| | |
|---|---|
| Where | DGIST Intelligent Bio-OptoMechatronics (IBOM) Lab, 2025 graduate summer internship |
| When | July to August 2025 (final presentation 2025-07-31) |
| My role | Whole pipeline: red-line detection, YOLO training, feature design, classifiers, evaluation |
| Sibling work | [Needle-insertion-force-prediction](https://github.com/chaechae618/Needle-insertion-force-prediction) and [Medical-Robotic-Arm-Segmentation](https://github.com/chaechae618/Medical-Robotic-Arm-Segmentation), from the same internship |

## Why this project

In an epidural injection the clinician steers the needle under C-arm fluoroscopy and keeps checking where the tip sits relative to the target boundary.
That check is repeated, manual and done under time pressure.
An automatic second opinion that says "the needle has crossed the limit" would reduce that load, and it is a building block for a robot-assisted procedure.

X-ray makes it harder than it sounds.
The images are noisy and low in contrast, and a needle is a thin bright line among bone edges.
Object detection alone is not enough either.
A box around the needle says where it is, not whether it is past the line.
The decision depends on the spatial relation between two objects, so the pipeline detects both and then reasons about their geometry.

## Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| Find the red line with HSV thresholds and morphology | Train a detector for the line | The line is a drawn annotation of a known colour. Two hue bands (red wraps around 0 and 180), then close, connect and open operations, recover it through X-ray noise without any training data |
| YOLOv8s for the needle (640 px, 50 epochs, mosaic and other augmentation) | Hand-crafted line detection for the needle too | Needle contrast varies too much between images for fixed thresholds. YOLOv8n at 416 px is kept as a fallback |
| 20 geometric features, then a classifier | An end-to-end CNN classifier on the image | 100 images are far too few for a CNN to learn "crossed". Features such as signed distances to the line, a crossing flag, penetration depth, safety margin and angle encode the question directly and can be inspected |
| Three MLPs blended with learned softmax weights | One MLP | On a tiny dataset single networks swing from seed to seed. The blend is steadier and still small |
| Supervised labels for all 100 images | The earlier self-supervised approach | The self-supervised version reached 89.8% but rested on 34 cases and assumptions that turned out wrong |
| Compare a plain binary classifier with a version that adds feature selection and minority augmentation | Ship one variant | The two scripts disagree on how much the extra steps help. Both still predict the same two classes (the second was originally named "multi-class") |

## How it works

```mermaid
flowchart LR
    A["C-arm X-ray"] --> B["HSV red mask<br/>2 hue bands + morphology"]
    A --> C["YOLOv8s<br/>needle box"]
    B --> D["red line x"]
    C --> E["needle box and angle"]
    D --> F["20 geometric features"]
    E --> F
    F --> G["3 MLPs<br/>softmax-weighted blend"]
    G --> H["safe / crossed"]
```

The appendix of the final slides also states a plain rule.
If the line's x-coordinate falls inside the needle box's horizontal span, the needle crosses.
That rule is the natural baseline for the learned classifier.

## Installation and usage

The X-ray images belong to the lab and are not included.
The ground-truth sets in `get_correct_ground_truth_labels()` are published empty.
Fill them with the IDs of your annotated cases.
Every image that is not listed is treated as safe, so a missing ID silently becomes a safe label.

```bash
pip install -r requirements.txt
python model/yolov8_needle_detection.py   # build the YOLO dataset and train the needle detector
python model/mlp_binary_classifier.py     # features + supervised MLP
python model/mlp_ensemble_classifier.py   # + feature selection, augmentation, 3-MLP ensemble
python eval/leakage_demo.py               # protocol check, needs only numpy and scikit-learn
```

## Evaluation

### What was reported

| Source | Accuracy | Note |
|---|---|---|
| Earlier self-supervised version | 89.8% | 34 cases, assumptions later found wrong |
| Final internship slides (2025-07-31) | 94.1% | MLP ensemble, binary |
| Portfolio | 87.25%, F1 0.88 | MLP ensemble |

The run logs behind these numbers were not kept, so none of them can be re-derived here.
What can be checked is how the scripts compute them.

### How the scripts score themselves

- `mlp_binary_classifier.py` splits the 100 images 80/20. After training, its final accuracy is computed over **all 100 originals**, so 80 of the scored images were in training.
- `mlp_ensemble_classifier.py` first selects features using every label, then augments the data with jittered copies. Only after that does it split the augmented set 75/25. Copies of the same image land on both sides of the split.

### How much can that add on its own?

`eval/leakage_demo.py` replays both protocols on features that are **pure noise**, with the real class balance of 30 crossed and 70 safe.
It uses the same feature selection recipe, the same jitter and the three ensemble widths.
On such data nothing can honestly beat the majority rate of 70%.

| Protocol on noise features, 20 repeats | Accuracy | F1 (safe) |
|---|---|---|
| A: train on 80%, score all 100 originals (binary script) | 91.9% (+-2.3) | 94.3% |
| B: select and augment first, score the augmented 25% split (ensemble script) | 91.8% (+-3.9) | |
| B: same model, score the 100 originals | 96.3% (+-1.7) | 97.3% |
| C: 5-fold CV, selection and augmentation inside each training fold | **58.1% (+-3.3)** | 71.2% |
| Always answer "safe" | 70.0% | 82.4% |

75% of protocol B's validation rows come from an image that also has a copy in training.
With no signal at all, the scripts' own protocols report numbers in the same range as the real results.
The real pipeline does have signal: the features are built to answer the question, and the line-in-box rule already encodes most of it.
But the published accuracies cannot separate that signal from the protocol.

### F1 is measured on the easy class

Both scripts compute F1 with "safe" (label 1) as the positive class.
A model that calls every image safe already scores F1 0.824.
For a safety check, the number that matters is how many crossed needles are caught, which is recall on the crossed class.
That number was never reported.

### Limitations

- 100 images from one setting, with the red line drawn by a clinician. In a live procedure there is no red line, and the boundary would have to be found from anatomy.
- Two images were dropped when building the YOLO dataset because their annotations failed.
- Validation doubled as the selection set. There is no untouched test set.

## What came next

At the 2025-07-31 presentation this pipeline formed the middle of the lab's procedure-assist picture.
The arm is segmented in camera images ([Medical-Robotic-Arm-Segmentation](https://github.com/chaechae618/Medical-Robotic-Arm-Segmentation)), the X-ray says whether the needle is past the limit, and the optical force signal marks the moment of puncture ([Needle-insertion-force-prediction](https://github.com/chaechae618/Needle-insertion-force-prediction)).

Roadmap:
1. Re-score with protocol C: stratified 5-fold, with selection and augmentation inside the folds.
2. Report recall on the crossed class first, and compare against the line-in-box rule.
3. Replace the drawn red line with a detected anatomical landmark so that the check works on unannotated images.
4. Collect images from more procedures before quoting accuracy again.

## Repository layout

```
model/yolov8_needle_detection.py   YOLO dataset preparation and needle detector training
model/mlp_binary_classifier.py     red line + needle -> 20 features -> supervised MLP
model/mlp_ensemble_classifier.py   feature selection, minority augmentation, 3-MLP ensemble
eval/leakage_demo.py               the three evaluation protocols on noise features
eval/leakage_demo_result.txt       its output
docs/JOURNEY.md                    how the pipeline and its evaluation evolved
```

## What I learned

With 100 images, the evaluation protocol decides the result more than the model does.
Selecting features or augmenting before the split looks harmless and is not.
The fastest way to see that was to run the same protocol on noise and watch it "succeed".
