# Journey: from detection to a safety decision

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Task framing (07-08) | What does "safe" mean on an X-ray? | Each image has one needle and one clinician-drawn red line; crossing means unsafe | Detect both objects, then reason about geometry |
| 2. Red line | Can colour alone find the line through X-ray noise? | Two HSV hue bands plus close, connect and open morphology | No learned model needed for the line |
| 3. Needle | Can a small detector find a thin, low-contrast needle? | YOLOv8s at 640 px with augmentation; YOLOv8n fallback | Turn the two detections into features |
| 4. Labels | Can the system label itself? | Self-supervised version: 89.8%, but on 34 cases and wrong assumptions | Switch to supervised labels for all 100 images |
| 5. Classifier | Which classifier on 20 geometric features? | Binary MLP, then a 3-MLP softmax-weighted ensemble with selection and augmentation; 94.1% in the final slides, 87.25% and F1 0.88 in the portfolio | Present at the 07-31 final |
| 6. Write-up (2026) | How were those numbers computed? | Scored partly on training images; noise features reach the same range | Corrected 5-fold protocol and crossed-class recall on the roadmap |

## 1. Task framing

The dataset was 100 spinal X-ray images from a C-arm.
Each image shows one needle and one red line that a clinician drew to mark the limit.
A needle that crosses the line is unsafe, and one that stays short of it is safe.
A detector can say where the needle is, but the safety question is about the relation between two objects.
So I split the problem into detecting both objects, then describing and classifying their geometry.

## 2. Red line

The red line is an annotation, not anatomy, and its colour is known.
Red wraps around the hue circle, so I thresholded two bands (0 to 15 and 165 to 180) with saturation and value above 50, and added a check on the raw BGR channels.
X-ray noise broke the mask into fragments, so three morphological passes clean it up:
1. A small elliptical close fills pinholes.
2. A vertical close reconnects the line.
3. An open removes specks.

A contour counts as the line only if it is tall (at least 20% of the image height), thin (height at least 3 times its width), away from the image border and still red on re-check.
The line's x-coordinate is the median x of that contour's points.

## 3. Needle

Fixed thresholds did not work for the needle, because its brightness changes with tissue depth and exposure.
I fine-tuned YOLOv8s at 640 pixels for 50 epochs with mosaic and colour augmentation.
A YOLOv8n configuration at 416 pixels serves as a fallback when memory is short.
Two images whose annotation files failed were left out of the YOLO dataset.

## 4. Labels

My first classifier tried to infer labels from the geometry itself.
It scored 89.8%, but it used only the 34 cases where the assumption looked safe, and the assumption was wrong for others.
I replaced it with supervised labels for all 100 images: 30 crossed and 70 safe.

## 5. Classifier

From the two detections I computed 20 features:
1. Signed distances from the needle's left edge, right edge and centre to the line.
2. A crossing flag and the validity of the intersection.
3. Penetration depth, safety margin and margin ratio.
4. Needle width, height, aspect ratio and angle.
5. Pattern flags for typical safe and dangerous layouts.

A plain MLP came first.
The second script adds feature selection, jittered copies of the minority class and an ensemble of three MLPs whose outputs are blended with learned softmax weights.
The final slides report 94.1% for this ensemble.
The portfolio reports 87.25% with F1 0.88.

## 6. Write-up

Re-reading the scripts, I found that neither result comes from images the model never saw.
The binary script trains on 80% but scores all 100 originals.
The ensemble script selects features with every label and augments before it splits, so copies of one image sit on both sides.
To see how much that matters, I replayed both protocols on pure-noise features with the same 30/70 balance (`eval/leakage_demo.py`).
They report accuracies in the same range as the real results.
A corrected 5-fold protocol on the same noise falls to chance.
F1 was also computed with "safe" as the positive class, where always answering "safe" already gives 0.824.
These findings do not mean the pipeline fails.
They mean its published numbers cannot show whether it works.
The corrected protocol and recall on crossed needles are now the first items on the roadmap.
