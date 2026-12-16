"""Evaluate trained weights on the held-out test split."""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/helmet/weights/best.pt")
    ap.add_argument("--data", default="data.yaml")
    a = ap.parse_args()

    m = YOLO(a.weights).val(data=a.data, split="test", iou=0.5)
    print(f"\nmAP@0.5       : {m.box.map50:.3f}")
    print(f"mAP@0.5:0.95  : {m.box.map:.3f}")
    print(f"Precision     : {m.box.mp:.3f}")
    print(f"Recall        : {m.box.mr:.3f}")
    for i, name in m.names.items():
        print(f"  AP@0.5 [{name}]: {m.box.ap50[i]:.3f}")


if __name__ == "__main__":
    main()
