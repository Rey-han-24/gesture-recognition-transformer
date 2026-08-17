import os
import urllib.request

MODELS = {
    "pose_landmarker.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}

for filename, url in MODELS.items():
    if not os.path.exists(filename):
        with st.spinner(f"Downloading {filename}..."):
            urllib.request.urlretrieve(url, filename)
import streamlit as st
import cv2
import torch
import json
import numpy as np
from collections import deque
from model import LandmarkTransformer

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── Page config ───────────────────────────────────────────────
st.set_page_config(page_title="Hand Gesture Recogniser", layout="centered")
st.title("🤟 Live Hand Gesture Recogniser")

# ── Load Transformer model ────────────────────────────────────
@st.cache_resource
def load_model():
    with open("transformer_config.json") as f:
        cfg = json.load(f)
    model = LandmarkTransformer(
        input_dim=cfg["input_dim"],
        d_model=cfg["d_model"],
        num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        num_classes=cfg["num_classes"],
    )
    model.load_state_dict(torch.load("landmark_transformer.pt", map_location="cpu"))
    model.eval()
    return model, cfg["classes"]

model, classes = load_model()

# ── Load MediaPipe landmarkers ────────────────────────────────
@st.cache_resource
def load_landmarkers():
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="pose_landmarker.task"),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    face_opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return (
        vision.PoseLandmarker.create_from_options(pose_opts),
        vision.HandLandmarker.create_from_options(hand_opts),
        vision.FaceLandmarker.create_from_options(face_opts),
    )

pose_det, hand_det, face_det = load_landmarkers()

# ── Landmark extraction (matches training exactly) ────────────
def extract_landmarks(frame_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    # Pose: 33 × 4 (x, y, z, visibility) = 132
    pose_result = pose_det.detect(mp_image)
    if pose_result.pose_landmarks:
        pose = [[lm.x, lm.y, lm.z, lm.visibility]
                for lm in pose_result.pose_landmarks[0]]
    else:
        pose = [[0, 0, 0, 0]] * 33

    # Face: 468 × 3 = 1404
    face_result = face_det.detect(mp_image)
    if face_result.face_landmarks:
        face = [[lm.x, lm.y, lm.z]
                for lm in face_result.face_landmarks[0]]
    else:
        face = [[0, 0, 0]] * 468

    # Hands: left + right, 21 × 3 each = 126
    hand_result = hand_det.detect(mp_image)
    left  = [[0, 0, 0]] * 21
    right = [[0, 0, 0]] * 21
    if hand_result.hand_landmarks:
        for i, handedness in enumerate(hand_result.handedness):
            label = handedness[0].category_name
            lms   = [[lm.x, lm.y, lm.z]
                     for lm in hand_result.hand_landmarks[i]]
            if label == "Left":
                left = lms
            else:
                right = lms

    return np.concatenate([
        np.array(pose).flatten(),   # 132
        np.array(face).flatten(),   # 1404
        np.array(left).flatten(),   # 63
        np.array(right).flatten(),  # 63
    ])  # total = 1662 ✓

# ── UI layout ─────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])
with col1:
    run = st.toggle("Start Camera", value=False)
    img_slot = st.empty()
with col2:
    st.markdown("### Prediction")
    pred_slot = st.empty()
    conf_slot = st.empty()
    buf_slot  = st.empty()
    st.markdown("---")
    st.markdown("**Gestures:**")
    for c in classes:
        st.markdown(f"- `{c}`")

# ── Camera loop ───────────────────────────────────────────────
if run:
    frame_buffer = deque(maxlen=40)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Camera not found. Try VideoCapture(1).")
    else:
        while run:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            try:
                lm = extract_landmarks(rgb)
            except Exception:
                lm = np.zeros(1662)

            frame_buffer.append(lm)

            # Show buffer fill progress until we have 40 frames
            buf_filled = len(frame_buffer)
            if buf_filled < 40:
                buf_slot.progress(buf_filled / 40,
                    text=f"Buffering: {buf_filled}/40 frames...")
                pred_slot.markdown("## —")
                conf_slot.empty()
            else:
                buf_slot.empty()
                seq = torch.tensor(
                    np.array(frame_buffer),
                    dtype=torch.float32
                ).unsqueeze(0)  # (1, 40, 1662)

                with torch.no_grad():
                    logits = model(seq)
                    probs  = torch.softmax(logits, dim=1)[0]
                    idx    = probs.argmax().item()
                    conf   = probs[idx].item()

                pred_slot.markdown(f"## {classes[idx].upper()}")
                conf_slot.progress(float(conf),
                    text=f"Confidence: {conf*100:.1f}%")

            img_slot.image(rgb, channels="RGB", width=380)

        cap.release()
else:
    img_slot.info("Toggle 'Start Camera' to begin.")