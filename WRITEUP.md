# Helmet Detection for Worksite Safety — Write-up

## What I built
A computer-vision system that detects whether workers wear helmets. I fine-tuned the pretrained Ultralytics **YOLOv8n** model on the Kaggle Hard Hat Detection dataset for two classes (`helmet`, `no-helmet`) and built a Streamlit app that draws boxes on images, videos and live webcam, and flags workers without helmets.

## Data
- Kaggle Hard Hat Detection: 5,000 images with Pascal VOC boxes (`helmet`, `head`, `person`).
- Converted to YOLO format; `head` → `no-helmet`, `person` dropped.
- Split 70 / 15 / 15 (train / val / test), fixed seed 42.

## Method and choices
- **YOLOv8n**: small and fast, works on CPU/webcam; transfer learning from COCO needs far less data and time than training from scratch.
- The evaluated checkpoint (`runs/helmet/weights/best.pt`) used image size 640, batch 16, and a 1-epoch training configuration on CPU. Early stopping patience was 15; YOLO's default augmentations were enabled.
- Confidence threshold 0.40 in the app trades a few missed detections for fewer false alarms.

## Results (test set)
Evaluated `runs/helmet/weights/best.pt` on the held-out test split (750 images).

| Metric | Value |
|---|---|
| mAP@0.5 | 0.879 |
| mAP@0.5:0.95 | 0.540 |
| Precision / Recall | 0.905 / 0.804 |
| AP@0.5 helmet / no-helmet | 0.892 / 0.867 |

These metrics are for the checkpoint named above. The separate 5-epoch run (`runs/helmet-6`) has validation metrics, but has not been evaluated on the test split here.

## Observations / limitations
- Inspect the validation examples from the separate 5-epoch run in `runs/helmet-6/val_batch*_pred.jpg`; these are qualitative validation outputs, not the evaluated test checkpoint.
- Dataset is class-imbalanced (more helmets than bare heads) and has limited lighting and camera-angle variety.
- A detection does not prove the helmet is worn correctly (e.g. unstrapped, held in hand).

## Future work
Larger model (YOLOv8s/m), more diverse data, object tracking to count unique workers, alert logging.
