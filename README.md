# Helmet Detection for Worksite Safety

Fine-tuned **YOLOv8n** that detects `helmet` and `no-helmet` on images, video and live webcam, with a **Streamlit** demo.

## Setup
```bash
pip install -r requirements.txt
```

## 1. Get the data
Download [Hard Hat Detection (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection) and unzip so you have `images/` and `annotations/`. Then convert to YOLO format (`helmet`→helmet, `head`→no-helmet, `person` ignored; 70/15/15 split):
```bash
python prepare_dataset.py --src path/to/hard-hat-detection --out datasets/hardhat
```

## 2. Train
```bash
python train.py --epochs 50            # add --device 0 for GPU
```
Best weights: `runs/helmet/weights/best.pt`. (Free GPU: run in Google Colab.)

## 3. Evaluate (mAP@0.5 on test split)
```bash
python evaluate.py
```

## 4. Demo
```bash
streamlit run app.py
```
Tabs: image upload, video upload, live webcam. Adjust the confidence threshold in the sidebar.

## Structure
| File | Purpose |
|---|---|
| `prepare_dataset.py` | VOC XML → YOLO labels + train/val/test split |
| `train.py` | Fine-tune YOLOv8n |
| `evaluate.py` | mAP@0.5, precision, recall per class |
| `app.py` | Streamlit demo |
| `WRITEUP.md` | 1–2 page report |

## Results
Fill in after training (see `WRITEUP.md`).
