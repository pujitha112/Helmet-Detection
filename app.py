
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Helmet Detection", page_icon="⛑️", layout="wide")
st.title("⛑️ Helmet Detection for Worksite Safety")

weights = st.sidebar.text_input("Weights path", "runs/helmet/weights/best.pt")
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


if not Path(weights).exists():
    st.error(f"Weights not found at `{weights}`. Train first with `python train.py`.")
    st.stop()
model = load_model(weights)


def detect(frame_bgr):
    """Return annotated RGB frame and (helmet, no_helmet) counts."""
    res = model.predict(frame_bgr, conf=conf, verbose=False)[0]
    cls = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.array([])
    helmets, bare = int((cls == 0).sum()), int((cls == 1).sum())
    return cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB), helmets, bare


def summary(helmets, bare):
    c1, c2 = st.columns(2)
    c1.metric("With helmet", helmets)
    c2.metric("Without helmet", bare)
    if bare:
        st.warning(f"⚠️ {bare} worker(s) without a helmet detected")


tab_img, tab_vid, tab_cam = st.tabs(["Image", "Video", "Webcam (live)"])

with tab_img:
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"], key="img")
    if f:
        bgr = cv2.cvtColor(np.array(Image.open(f).convert("RGB")), cv2.COLOR_RGB2BGR)
        out, h, b = detect(bgr)
        st.image(out, use_container_width=True)
        summary(h, b)

with tab_vid:
    f = st.file_uploader("Upload a short video", type=["mp4", "avi", "mov"], key="vid")
    if f and st.button("Run detection"):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read()); tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        slot, stats = st.empty(), st.empty()
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            out, h, b = detect(frame)
            slot.image(out, use_container_width=True)
            stats.write(f"With helmet: **{h}** | Without helmet: **{b}**")
        cap.release()
        st.success("Done.")

with tab_cam:
    st.caption("Runs on the machine hosting the app (use locally).")
    run = st.checkbox("Start webcam")
    slot, stats = st.empty(), st.empty()
    if run:
        cap = cv2.VideoCapture(0)
        while run and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Cannot read from webcam."); break
            out, h, b = detect(frame)
            slot.image(out, use_container_width=True)
            stats.write(f"With helmet: **{h}** | Without helmet: **{b}**")
        cap.release()
