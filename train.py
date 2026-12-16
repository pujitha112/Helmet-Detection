"""Fine-tune pretrained YOLOv8n on the helmet / no-helmet dataset."""
import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU")
    a = ap.parse_args()

    model = YOLO("yolov8n.pt")  # pretrained on COCO
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                device=a.device, project=str(Path(__file__).resolve().parent / "runs"),
                name="helmet", patience=15)
    print("Best weights: runs/helmet/weights/best.pt")


if __name__ == "__main__":
    main()
