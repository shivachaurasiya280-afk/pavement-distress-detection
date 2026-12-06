"""Web demo: upload a road photo, see detected cracks/potholes and a condition score.

    python app.py                       # opens http://127.0.0.1:7860
    python app.py --share               # public link (useful on Colab)
"""
import argparse
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from src.inference import detect, draw, load_model, summarize


def build(weights: str):
    model = load_model(weights)

    def predict(image_rgb: np.ndarray, conf: float):
        if image_rgb is None:
            return None, "Upload an image first.", []
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        dets = detect(model, bgr, conf)
        s = summarize(dets, bgr.shape)
        annotated = cv2.cvtColor(draw(bgr, dets), cv2.COLOR_BGR2RGB)
        counts = "\n".join(f"- {k.replace('_', ' ')}: {v}" for k, v in s["counts"].items())
        md = (f"### Road condition: **{s['rating']}** ({s['condition_score']}/100)\n"
              f"{counts or 'No distress detected.'}")
        table = [[d["class"].replace("_", " "), round(d["conf"], 2)] for d in dets]
        return annotated, md, table

    examples = [[str(p), 0.25] for p in sorted(Path("samples").glob("*.jpg"))]
    with gr.Blocks(title="Pavement Distress Detection") as demo:
        gr.Markdown("# Pavement Distress Detection\nUpload a road photo to find cracks, "
                    "potholes and patches.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Road image")
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Detections")
                out_md = gr.Markdown()
                out_tbl = gr.Dataframe(headers=["damage", "confidence"], label="Details")
        btn.click(predict, [inp, conf], [out_img, out_md, out_tbl])
        if examples:
            gr.Examples(examples, [inp, conf])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/best.pt")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not Path(a.weights).exists():
        raise SystemExit(f"{a.weights} not found. Train first (train.py) or pass --weights.")
    build(a.weights).launch(share=a.share, server_port=a.port)
