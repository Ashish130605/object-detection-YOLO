"""Streamlit app: construction PPE detection with a fine-tuned YOLO11n model (best.pt)."""
from pathlib import Path

import streamlit as st

from detector import WEIGHTS_PATH, detect, load_model, prepare_image, to_png_bytes

st.set_page_config(page_title="PPE Object Detection | YOLO11n", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Loading the fine-tuned YOLO11n model…")
def get_model():
    return load_model(WEIGHTS_PATH)


st.title("🦺 Construction PPE Object Detection")
st.caption("YOLO11n fine-tuned on the Ultralytics Construction-PPE dataset. Upload an image to detect "
           "helmets, vests, gloves, boots, goggles, people and forklifts, as well as missing-PPE cases.")

try:
    model = get_model()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Detections below this confidence are hidden.")
    iou = st.slider("NMS IoU threshold", 0.10, 0.90, 0.45, 0.05,
                    help="Overlap above which duplicate boxes are suppressed.")
    st.markdown("**Model:** fine-tuned `best.pt` (YOLO11n)")
    with st.expander(f"Detectable classes ({len(model.names)})"):
        st.write(", ".join(model.names.values()))

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
if uploaded is None:
    st.info("👆 Upload a construction-site image to start.")
    st.stop()

try:
    image = prepare_image(uploaded)
except Exception:
    st.error("Could not read this file as an image. Please upload a JPG, PNG, BMP or WEBP file.")
    st.stop()

with st.spinner("Detecting objects…"):
    result = detect(model, image, conf=conf, iou=iou)

left, right = st.columns(2)
with left:
    st.subheader("Original image")
    st.image(image)
with right:
    st.subheader("Detected objects")
    st.image(result.annotated)

m1, m2, m3 = st.columns(3)
m1.metric("Total objects detected", result.count)
m2.metric("Distinct classes", result.detections["Object"].nunique() if result.count else 0)
m3.metric("Inference time", f"{result.inference_ms:.0f} ms")

if result.count:
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Objects per class**")
        st.dataframe(result.counts_by_class().rename_axis("Object").reset_index(name="Count"), hide_index=True)
    with c2:
        st.markdown("**Detections (label, confidence, box in pixels)**")
        st.dataframe(result.detections, hide_index=True)
else:
    st.warning("No objects detected at this confidence threshold. Try lowering it in the sidebar.")

stem = Path(uploaded.name).stem
d1, d2 = st.columns(2)
d1.download_button("⬇️ Download annotated image (PNG)", data=to_png_bytes(result.annotated),
                   file_name=f"{stem}_detections.png", mime="image/png")
d2.download_button("⬇️ Download detections (CSV)", data=result.detections.to_csv(index=False).encode(),
                   file_name=f"{stem}_detections.csv", mime="text/csv", disabled=not result.count)

st.divider()
st.caption("Dataset: Ultralytics Construction-PPE (CC BY 4.0). Model: Ultralytics YOLO11n (AGPL-3.0), fine-tuned. "
           "Built with Streamlit.")
