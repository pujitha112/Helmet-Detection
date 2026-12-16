"""Convert the Kaggle Hard Hat Detection dataset (Pascal VOC XML) to YOLO format.

Kaggle dataset: andrewmvd/hard-hat-detection
Source classes: helmet, head, person
Mapping:  helmet -> 0 (helmet),  head -> 1 (no-helmet),  person -> ignored

Usage:
    python prepare_dataset.py --src path/to/hard-hat-detection --out datasets/hardhat
(--src must contain the `images/` and `annotations/` folders)
"""
import argparse, random, shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASS_MAP = {"helmet": 0, "head": 1}


def convert(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    w = float(root.find("size/width").text)
    h = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_MAP:
            continue
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{CLASS_MAP[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return root.find("filename").text, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/hardhat")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    xmls = sorted((src / "annotations").glob("*.xml"))
    random.Random(a.seed).shuffle(xmls)
    n = len(xmls)
    splits = {"train": xmls[: int(.7 * n)],
              "val": xmls[int(.7 * n): int(.85 * n)],
              "test": xmls[int(.85 * n):]}

    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        kept = 0
        for x in items:
            fname, lines = convert(x)
            img = src / "images" / fname
            if not img.exists() or not lines:
                continue
            shutil.copy(img, out / "images" / split / img.name)
            (out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
            kept += 1
        print(f"{split}: {kept} images")


if __name__ == "__main__":
    main()
