# Pavement Distress Detection (YOLO + RDD2022)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shivachaurasiya280-afk/pavement-distress-detection/blob/main/notebooks/train_colab.ipynb)

Detects road damage in photos and videos using deep learning:

| Class | Meaning | RDD2022 code |
|---|---|---|
| `longitudinal_crack` | crack along the road direction | D00 |
| `transverse_crack` | crack across the road | D10 |
| `alligator_crack` | net-like / fatigue cracking | D20 |
| `pothole` | pothole | D40 |
| `patch` | repaired patch | Repair |

Each image also gets a simple **road condition score (0-100)** and rating (Good / Fair / Poor / Very poor), based on how many damages there are, their type and their size.

Model: [Ultralytics YOLO](https://docs.ultralytics.com) (default `yolo26n`). Dataset: [RDD2022](https://github.com/sekilab/RoadDamageDetector), about 47k road images from India, Japan, Czech, Norway, USA and China.

---

## Easiest way: Google Colab (free GPU, nothing to install)

1. Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) on GitHub and click **Open in Colab**, or go to [colab.research.google.com](https://colab.research.google.com) → `File` → `Open notebook` → `GitHub` tab → paste this repo's URL.
2. `Runtime` → `Change runtime type` → **T4 GPU**.
3. Run the cells top to bottom. It downloads data, trains, saves the model to your Google Drive, and gives you a public web demo link.

## Run on your own computer

Needs Python 3.10+.

```bash
git clone https://github.com/shivachaurasiya280-afk/pavement-distress-detection.git
cd pavement-distress-detection
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Download data
```bash
python scripts/download_rdd2022.py --countries India Czech
```
Countries: `India Japan Czech United_States China_MotorBike China_Drone Norway` or `all` (~13 GB).
If a link fails, download the zip by hand from the [RDD2022 page](https://github.com/sekilab/RoadDamageDetector) or [figshare](https://figshare.com/articles/dataset/21431547), put it in `data/raw/`, and run the same command with `--skip-download`.

### 2. Convert to YOLO format
```bash
python scripts/convert_to_yolo.py --src data/rdd2022 --out data/yolo
```

### 3. Train
```bash
python train.py --data data/yolo/data.yaml --epochs 50            # GPU
python train.py --data data/yolo/data.yaml --epochs 1 --imgsz 320 --device cpu   # quick CPU test
```
The best model is saved to `weights/best.pt`. Graphs (mAP, confusion matrix, etc.) are in `runs/pavement/exp/`.
Interrupted? `python train.py --resume --name exp`

### 4. Detect
```bash
python detect.py --source path/to/road.jpg
python detect.py --source path/to/folder/
python detect.py --source dashcam.mp4
```
Annotated results and `report.csv` go to `outputs/`.

### 5. Web demo
```bash
python app.py            # open http://127.0.0.1:7860
python app.py --share    # public link
```
Put a few `.jpg` road photos in `samples/` and they show up as clickable examples.

---

## Project structure
```
scripts/download_rdd2022.py   download + unzip RDD2022
scripts/convert_to_yolo.py    Pascal VOC XML -> YOLO labels, train/val split, data.yaml
src/classes.py                class names, label mapping, severity weights, colours
src/inference.py              detection, condition score, drawing boxes
train.py                      training
detect.py                     inference on image / folder / video
app.py                        Gradio web app
notebooks/train_colab.ipynb   step-by-step Colab notebook
```

## Using your own labelled photos
Label images with [LabelImg](https://github.com/HumanSignal/labelImg) or [CVAT](https://www.cvat.ai) in **Pascal VOC** format using the names `D00, D10, D20, D40, Repair`, put the images and XMLs in a folder, and run `convert_to_yolo.py --src your_folder`. To add a new class, edit `src/classes.py`.

## Tips for better accuracy
- Use more data (add `Japan`, `United_States`).
- Use a bigger model: `--model yolo26s.pt` or `yolo26m.pt`.
- Train longer (`--epochs 100`) and at higher resolution (`--imgsz 800`) if your GPU allows.
- Note: only some RDD2022 countries label `Repair`, so the `patch` class has less data than the others.

## Notes
- The condition score is a simple heuristic for demos, not an official pavement condition index (PCI).
- RDD2022 citation: Arya et al., *RDD2022: A multi-national image dataset for automatic Road Damage Detection*, [arXiv:2209.08538](https://arxiv.org/abs/2209.08538).
