"""Real-time object detection web app: image, video and webcam with YOLOv8."""
import tempfile

import cv2
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Object Detection", page_icon="🎯", layout="wide")


@st.cache_resource
def load(weights):
    return YOLO(weights)


st.title("🎯 Real-time Object Detection")
with st.sidebar:
    weights = st.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"])
    conf = st.slider("Confidence", 0.05, 0.95, 0.35, 0.05)
    mode = st.radio("Source", ["Image", "Video", "Webcam"])
model = load(weights)


def show_counts(result):
    names = result.names
    counts = {}
    for c in result.boxes.cls.int().tolist():
        counts[names[c]] = counts.get(names[c], 0) + 1
    if counts:
        st.sidebar.subheader("Detected")
        st.sidebar.json(counts)


if mode == "Image":
    f = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if f:
        img = Image.open(f).convert("RGB")
        r = model.predict(img, conf=conf, verbose=False)[0]
        c1, c2 = st.columns(2)
        c1.image(img, caption="Input", use_container_width=True)
        c2.image(r.plot()[:, :, ::-1], caption="Detections", use_container_width=True)
        show_counts(r)

elif mode == "Video":
    f = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if f:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read())
        frame_box = st.empty()
        for r in model.predict(tmp.name, conf=conf, stream=True, verbose=False):
            frame_box.image(r.plot()[:, :, ::-1], use_container_width=True)

else:
    run = st.toggle("Start webcam")
    frame_box = st.empty()
    cap = cv2.VideoCapture(0)
    while run and cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            st.warning("Webcam not available")
            break
        r = model.predict(frame, conf=conf, verbose=False)[0]
        frame_box.image(r.plot()[:, :, ::-1], use_container_width=True)
    cap.release()
