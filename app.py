#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
-------------------------------------------------
   @File Name:     app.py
   @Author:        Luyao.zhang (modified by ChatGPT)
   @Date:          2023/5/15
   @Description:   Streamlit UI for YOLOv8 (safe load + no NameError)
-------------------------------------------------
"""
from pathlib import Path
import streamlit as st
import torch

import config
from utils import load_model, infer_uploaded_image, infer_uploaded_video, infer_uploaded_webcam


# ✅ 最安全兜底：只 allowlist DetectionModel（不关闭 weights_only）
# 放在模型加载之前，确保 Ultralytics 内部 torch.load 能通过
try:
    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
        from ultralytics.nn.tasks import DetectionModel
        torch.serialization.add_safe_globals([DetectionModel])
except Exception:
    pass


st.set_page_config(
    page_title="Interactive Interface for YOLOv8",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Interactive Interface for YOLOv8")
st.sidebar.header("DL Model Config")

task_type = st.sidebar.selectbox("Select Task", ["Detection"])
if task_type != "Detection":
    st.error("Currently only 'Detection' is implemented.")
    st.stop()

model_type = st.sidebar.selectbox("Select Model", config.DETECTION_MODEL_LIST)
confidence = float(st.sidebar.slider("Select Model Confidence", 30, 100, 50)) / 100.0

if not model_type:
    st.error("Please select a model in the sidebar.")
    st.stop()

model_path = Path(config.DETECTION_MODEL_DIR) / str(model_type)

if not model_path.exists():
    st.error(f"Model file not found: {model_path}")
    st.info(
        "Check that config.DETECTION_MODEL_DIR points to the correct directory and the weight file exists.\n\n"
        f"Current DETECTION_MODEL_DIR: {getattr(config, 'DETECTION_MODEL_DIR', None)}\n"
        f"Selected model: {model_type}"
    )
    st.stop()


@st.cache_resource(show_spinner="Loading YOLO model...")
def load_model_cached(model_p: str):
    return load_model(model_p)

try:
    model = load_model_cached(str(model_path))
except Exception as e:
    st.error(f"Unable to load model from: {model_path}")
    st.exception(e)
    st.stop()


st.sidebar.header("Image/Video Config")
source_selectbox = st.sidebar.selectbox("Select Source", config.SOURCES_LIST)

if source_selectbox == config.SOURCES_LIST[0]:  # Image
    infer_uploaded_image(confidence, model)
elif source_selectbox == config.SOURCES_LIST[1]:  # Video
    infer_uploaded_video(confidence, model)
elif source_selectbox == config.SOURCES_LIST[2]:  # Webcam
    infer_uploaded_webcam(confidence, model)
else:
    st.error("Currently only 'Image', 'Video', and 'Webcam' sources are implemented.")
    st.stop()
