"""Detect pavement distress in an image, a folder of images, or a video.

Usage:
    python detect.py --source samples/road.jpg
    python detect.py --source my_photos/            # whole folder
    python detect.py --source dashcam.mp4           # video
Results go to outputs/ (annotated images/video + report.csv).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2

from src.inference import detect, draw, load_model, summarize

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def run_images(model, paths, out_dir, conf, imgsz):
    rows = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"skip (cannot read): {p}")
            continue
        dets = detect(model, img, conf, imgsz)
        s = summarize(dets, img.shape)
        cv2.imwrite(str(out_dir / p.name), draw(img, dets))
        print(f"{p.name}: {s['rating']} ({s['condition_score']})  {s['counts']}")
        rows.append({"image": p.name, "rating": s["rating"],
                     "condition_score": s["condition_score"],
                     "detections": len(dets), "counts": json.dumps(s["counts"])})
    if rows:
        with open(out_dir / "report.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nReport: {out_dir / 'report.csv'}")


def run_video(model, path, out_dir, conf, imgsz):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = out_dir / f"{path.stem}_detected.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(draw(frame, detect(model, frame, conf, imgsz)))
        n += 1
        if n % 50 == 0:
            print(f"  {n} frames")
    cap.release()
    writer.release()
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="image, folder or video")
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    if not Path(args.weights).exists():
        raise SystemExit(f"{args.weights} not found. Train first (train.py) or pass --weights.")
    model = load_model(args.weights)
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        run_images(model, sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS),
                   out, args.conf, args.imgsz)
    elif src.suffix.lower() in VID_EXTS:
        run_video(model, src, out, args.conf, args.imgsz)
    else:
        run_images(model, [src], out, args.conf, args.imgsz)


if __name__ == "__main__":
    main()
