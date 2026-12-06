"""Train a YOLO model to detect pavement distress.

Usage (Colab / any GPU machine):
    python train.py --data data/yolo/data.yaml --model yolo26n.pt --epochs 50
Quick CPU smoke test:
    python train.py --data data/yolo/data.yaml --epochs 1 --imgsz 320 --device cpu

Best weights end up in runs/pavement/<name>/weights/best.pt and are copied to weights/best.pt
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--model", default="yolo26n.pt",
                    help="yolo26n.pt (fast) / yolo26s.pt (better) / yolo11n.pt / yolov8n.pt ...")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto pick for your GPU")
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (default: auto)")
    ap.add_argument("--name", default="exp")
    ap.add_argument("--patience", type=int, default=15, help="early stop if no improvement")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run")
    args = ap.parse_args()

    project = Path("runs/pavement").resolve()  # absolute, so Ultralytics doesn't nest it
    if args.resume:
        model = YOLO(str(project / args.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project=str(project),
            name=args.name,
            exist_ok=True,
            patience=args.patience,
            # Road photos: horizontal flip is fine, vertical flip is not realistic
            fliplr=0.5,
            flipud=0.0,
            plots=True,
        )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if best.exists():
        Path("weights").mkdir(exist_ok=True)
        shutil.copy2(best, "weights/best.pt")
        print("\nSaved best model to weights/best.pt")
        print(f"Training plots and metrics: {model.trainer.save_dir}")


if __name__ == "__main__":
    main()
