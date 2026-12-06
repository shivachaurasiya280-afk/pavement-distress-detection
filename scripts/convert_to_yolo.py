"""Convert RDD2022 Pascal-VOC XML annotations to YOLO format and make a train/val split.

Usage:
    python scripts/convert_to_yolo.py --src data/rdd2022 --out data/yolo --val 0.15

Works on any folder that contains *.xml VOC annotations next to (or near) their images,
so you can also use it for your own labelled road photos.
Writes data/yolo/data.yaml which train.py uses.
"""
import argparse
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classes import CLASS_NAMES, LABEL_MAP  # noqa: E402
from PIL import Image  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_image(xml_path: Path, filename: str | None) -> Path | None:
    stem = xml_path.stem
    # RDD2022 layout: <country>/train/annotations/xmls/x.xml  +  <country>/train/images/x.jpg
    candidates_dirs = [xml_path.parent, xml_path.parent.parent / "images",
                       xml_path.parent.parent.parent / "images"]
    for d in candidates_dirs:
        if filename and (d / filename).exists():
            return d / filename
        for ext in IMG_EXTS:
            if (d / f"{stem}{ext}").exists():
                return d / f"{stem}{ext}"
    return None


def read_xml(xml_path: Path):
    """Return (filename, width, height, [(label, x1, y1, x2, y2), ...])."""
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    w = float(size.findtext("width") or 0) if size is not None else 0
    h = float(size.findtext("height") or 0) if size is not None else 0
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        coords = tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append(((obj.findtext("name") or "").strip(), *coords))
    return root.findtext("filename"), w, h, boxes


def to_yolo_lines(boxes, w, h, stats: Counter):
    lines = []
    for name, x1, y1, x2, y2 in boxes:
        stats[name] += 1
        if name not in LABEL_MAP:
            continue
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        lines.append(f"{LABEL_MAP[name]} {cx:.6f} {cy:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/rdd2022")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--val", type=float, default=0.15, help="fraction for validation")
    ap.add_argument("--keep-empty", type=float, default=0.3,
                    help="fraction of images with no damage to keep (negatives)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    xmls = sorted(src.rglob("*.xml"))
    if not xmls:
        sys.exit(f"No .xml annotations found under {src}. Did the download/extract work?")

    random.seed(args.seed)
    stats, items, missing = Counter(), [], 0
    for xp in xmls:
        fname, w, h, boxes = read_xml(xp)
        img = find_image(xp, fname)
        if img is None:
            missing += 1
            continue
        if w <= 0 or h <= 0:  # size missing in XML -> read it from the image
            with Image.open(img) as im:
                w, h = im.size
        lines = to_yolo_lines(boxes, w, h, stats)
        if not lines and random.random() > args.keep_empty:
            continue
        items.append((img, lines))

    random.shuffle(items)
    n_val = max(1, int(len(items) * args.val))
    splits = {"val": items[:n_val], "train": items[n_val:]}

    for split, rows in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lines in rows:
            # prefix with parent folder names so files from different countries never clash
            prefix = img.parents[2].name if len(img.parents) > 2 else ""
            uid = img.stem if not prefix or img.stem.startswith(prefix) else f"{prefix}_{img.stem}"
            shutil.copy2(img, out / "images" / split / f"{uid}{img.suffix.lower()}")
            (out / "labels" / split / f"{uid}.txt").write_text("\n".join(lines))

    yaml = out / "data.yaml"
    yaml.write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n")

    print(f"XML files: {len(xmls)}   images missing: {missing}")
    print(f"train: {len(splits['train'])}   val: {len(splits['val'])}")
    print("Raw labels seen:", dict(stats.most_common()))
    print(f"Wrote {yaml}\nNext step: python train.py --data {yaml}")


if __name__ == "__main__":
    main()
