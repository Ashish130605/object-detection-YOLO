# 🦺 Construction PPE Object Detection (YOLO11n + Streamlit)

A Streamlit web app that detects personal protective equipment (PPE) on construction sites.
It uses **YOLO11n fine-tuned on the Ultralytics Construction-PPE dataset**. The app loads the
fine-tuned weights `weights/best.pt`, not the original COCO `yolo11n.pt`.

**Live demo:** [demo](https://object-detection-yolo-nh6r5lsrdyuychxvwmxsgx.streamlit.app/)

## Features
- Upload an image (JPG / PNG / BMP / WEBP) and view the original
- Bounding boxes with class labels and confidence scores
- Total number of detected objects, per-class counts, and a detection table
- Adjustable confidence and NMS IoU thresholds
- Download the annotated image (PNG) and the detections (CSV)

## Classes (12)
`helmet`, `gloves`, `vest`, `boots`, `goggles`, `Person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `forklift`, `no_vest`

## Model performance (held-out test split, 80 images)
| Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| 0.869 | 0.646 | 0.741 | 0.705 | 0.501 |

Training: 30 epochs, imgsz 640, batch 16, on Google Colab
(Tesla T4), Ultralytics 8.4.230.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501. Test images are in `sample_images/`.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository (`weights/best.pt` is about 5 MB, well under GitHub's limits).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **Create app → Deploy a public app from GitHub**, then pick the repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, choose Python 3.12. No secrets are needed.
5. Click **Deploy**. The app gets a URL like `https://<your-app>.streamlit.app`.

## Project structure
```
app.py            Streamlit UI
detector.py       Model loading and inference helpers
weights/best.pt   Fine-tuned YOLO11n weights
sample_images/    Unseen test images for the demo
requirements.txt  Python dependencies (CPU-only PyTorch)
packages.txt      System libraries for OpenCV
```

## Acknowledgements and licences
- **Dataset:** Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://docs.ultralytics.com/datasets/detect/construction-ppe/
- **Pretrained model:** Ultralytics YOLO11n (`yolo11n.pt`), https://docs.ultralytics.com/models/yolo11/,
  https://github.com/ultralytics/ultralytics. Ultralytics software and models are licensed under **AGPL-3.0**,
  and models trained with it (including this `best.pt`) fall under the same terms. Keep this repository open source
  under AGPL-3.0, or obtain an Ultralytics Enterprise licence.
- **Libraries:** PyTorch, Ultralytics, Streamlit, Pillow, NumPy, pandas, OpenCV.
