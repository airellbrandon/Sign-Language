import os
import json
import time
import urllib.request
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
    from av import VideoFrame
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_INSTALLED = True
    MP_SOLUTIONS_AVAILABLE = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
except ImportError:
    MEDIAPIPE_INSTALLED = False
    MP_SOLUTIONS_AVAILABLE = False

# ==========================================
# 1. KONFIGURASI HALAMAN & STYLING
# ==========================================
st.set_page_config(
    page_title="ASL Alphabet Recognition — MLOps",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] span,
    [data-testid="stMain"] small,
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"] div {
        color: #0F172A !important;
    }

    [data-testid="stCameraInput"] video {
        transform: scaleX(-1) !important;
        -webkit-transform: scaleX(-1) !important;
    }

    .hero-header {
        background: linear-gradient(125deg, #00549A 0%, #0369A1 72%, #F58220 145%);
        border-radius: 12px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.35rem;
        box-shadow: 0 6px 18px rgba(0, 84, 154, 0.16);
    }
    .hero-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF !important;
        letter-spacing: -0.02em;
    }
    .hero-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.92rem;
        color: rgba(255, 255, 255, 0.92) !important;
    }
    .hero-badge {
        display: inline-block;
        background-color: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.32);
        color: #FFFFFF !important;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F2537 0%, #16324A 100%) !important;
        border-right: 1px solid #1E3A5F;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label p,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] input {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
    }

    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #475569 !important;
        font-weight: 600 !important;
        padding: 0.65rem 1.1rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00549A !important;
        border-bottom: 3px solid #F58220 !important;
    }

    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #00549A;
        border-radius: 12px;
        padding: 1.15rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.9rem;
    }
    .sentence-box {
        background-color: #FFFFFF;
        border: 2px solid #00549A;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 14px rgba(0, 84, 154, 0.08);
    }
    .sentence-text {
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F172A !important;
        background-color: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
        min-height: 3.1rem;
        word-wrap: break-word;
        margin-top: 0.45rem;
    }
    .result-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #CBD5E1;
        border-left: 6px solid #F58220;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
        margin-bottom: 1rem;
    }
    .result-letter {
        font-size: 3rem;
        font-weight: 800;
        color: #00549A !important;
        line-height: 1.05;
        margin: 0.25rem 0;
    }
    .pill-tag {
        display: inline-block;
        background-color: #EFF6FF;
        color: #00549A !important;
        border: 1px solid #BFDBFE;
        padding: 0.22rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.45rem;
    }
    .pill-tag-orange {
        display: inline-block;
        background-color: #FFF7ED;
        color: #C2410C !important;
        border: 1px solid #FED7AA;
        padding: 0.22rem 0.65rem;
        border-radius: 6px;
        font-size: 0.82rem;
        font-weight: 600;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        border: 1.5px dashed #0284C7 !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploaderDropzone"] div,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] small {
        color: #334155 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #EFF6FF !important;
        color: #00549A !important;
        border: 1px solid #93C5FD !important;
    }

    .stButton > button {
        background: linear-gradient(90deg, #00549A 0%, #0284C7 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.52rem 1rem !important;
        font-weight: 600 !important;
        box-shadow: 0 3px 10px rgba(0, 84, 154, 0.2);
        transition: all 0.2s ease;
    }
    .stButton > button p, .stButton > button span {
        color: #FFFFFF !important;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #F58220 0%, #EA580C 100%) !important;
        box-shadow: 0 5px 14px rgba(245, 130, 32, 0.28);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.getenv("MODEL_PATH", "saved_models/asl_best_model.keras")
CLASS_NAMES_PATH = os.getenv("CLASS_NAMES_PATH", "saved_models/class_names.json")
MP_TASK_PATH = Path("saved_models/hand_landmarker.task")
MP_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "inference_logs.csv"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_INFER_LOCK = threading.Lock()

DEFAULT_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space"
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ==========================================
# 2. LOAD MODEL, LABELS & MEDIAPIPE TASK
# ==========================================
@st.cache_resource
def load_asl_model(path: str):
    if not os.path.exists(path):
        return None
    loaded = tf.keras.models.load_model(path)
    # Warm-up sekali saat model dimuat agar frame pertama webcam tidak freeze
    dummy = np.zeros((1, 200, 200, 1), dtype=np.float32)
    _ = loaded(dummy, training=False)
    return loaded


@st.cache_data
def load_class_names(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES


@st.cache_resource
def ensure_mp_task_model():
    if MP_TASK_PATH.exists():
        return str(MP_TASK_PATH)
    try:
        MP_TASK_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MP_TASK_URL, str(MP_TASK_PATH))
        return str(MP_TASK_PATH)
    except Exception:
        return None


# ==========================================
# 3. MEDIAPIPE HAND DETECTOR & SKELETON DRAWER
# ==========================================
def make_square_bbox(
    x_min: int, y_min: int, x_max: int, y_max: int, img_w: int, img_h: int, pad_ratio: float = 0.12
):
    box_w = x_max - x_min
    box_h = y_max - y_min
    side = int(max(box_w, box_h) * (1.0 + pad_ratio * 2))
    side = max(side, 120)

    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    half = side // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(img_w, cx + half)
    y2 = min(img_h, cy + half)
    return (x1, y1, x2, y2)


def crop_with_soft_background(img: np.ndarray, bbox: tuple, landmarks_px: list | None):
    x1, y1, x2, y2 = bbox
    patch = img[y1:y2, x1:x2].copy()
    if landmarks_px is None or len(landmarks_px) < 5:
        return patch

    ph, pw = patch.shape[:2]
    local_pts = np.array(
        [[px - x1, py - y1] for (px, py) in landmarks_px], dtype=np.int32
    )
    hull = cv2.convexHull(local_pts)

    # Buat mask poligon tangan dan lebarkan sedikit agar tepi seluruh jari tetap tajam
    mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    dilate_k = max(15, int(min(ph, pw) * 0.14) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Haluskan batas mask agar tidak muncul garis tepi buatan yang mengacaukan CNN
    feather_k = max(21, (int(min(ph, pw) * 0.18) | 1))
    soft_mask = cv2.GaussianBlur(mask, (feather_k, feather_k), 0).astype(np.float32) / 255.0
    if patch.ndim == 3:
        soft_mask = np.expand_dims(soft_mask, axis=-1)

    # Blur latar belakang di luar tangan untuk meredam tekstur ruangan yang ramai
    blur_k = max(31, (int(min(ph, pw) * 0.25) | 1))
    blurred_patch = cv2.GaussianBlur(patch, (blur_k, blur_k), 0)

    blended = (
        patch.astype(np.float32) * soft_mask
        + blurred_patch.astype(np.float32) * (1.0 - soft_mask)
    )
    return blended.astype(np.uint8)


def draw_hand_skeleton(img: np.ndarray, landmarks_px: list, is_bgr: bool = True):
    line_color = (245, 130, 32) if is_bgr else (32, 130, 245)
    dot_color = (255, 255, 255)
    ring_color = (154, 84, 0) if is_bgr else (0, 84, 154)

    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(landmarks_px) and end_idx < len(landmarks_px):
            cv2.line(img, landmarks_px[start_idx], landmarks_px[end_idx], line_color, 2, cv2.LINE_AA)

    for px, py in landmarks_px:
        cv2.circle(img, (px, py), 5, ring_color, -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), 2, dot_color, -1, cv2.LINE_AA)


def crop_center_roi(img: np.ndarray, roi_ratio: float = 0.65):
    h, w = img.shape[:2]
    side = int(min(h, w) * roi_ratio)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    x2 = x1 + side
    y2 = y1 + side
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


class MediaPipeHandTracker:
    """Wrapper terpadu untuk MediaPipe Hands (Solutions API & Tasks API)."""

    def __init__(self, static_image_mode: bool = False, min_conf: float = 0.5):
        self.backend = None
        self.detector = None

        if not MEDIAPIPE_INSTALLED:
            return

        if MP_SOLUTIONS_AVAILABLE:
            self.backend = "solutions"
            self.detector = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=1,
                min_detection_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        else:
            task_model = ensure_mp_task_model()
            if task_model is not None:
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                base_options = mp_python.BaseOptions(model_asset_path=task_model)
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=min_conf,
                    min_tracking_confidence=min_conf,
                )
                self.detector = mp_vision.HandLandmarker.create_from_options(options)
                self.backend = "tasks"

    def detect(self, img_rgb: np.ndarray):
        if self.detector is None:
            return None, None

        h, w = img_rgb.shape[:2]
        contiguous_rgb = np.ascontiguousarray(img_rgb)

        if self.backend == "solutions":
            res = self.detector.process(contiguous_rgb)
            if not res.multi_hand_landmarks:
                return None, None
            lm_list = res.multi_hand_landmarks[0].landmark
            landmarks_px = [(int(p.x * w), int(p.y * h)) for p in lm_list]
        elif self.backend == "tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
            res = self.detector.detect(mp_image)
            if not res.hand_landmarks:
                return None, None
            lm_list = res.hand_landmarks[0]
            landmarks_px = [(int(p.x * w), int(p.y * h)) for p in lm_list]
        else:
            return None, None

        xs = [pt[0] for pt in landmarks_px]
        ys = [pt[1] for pt in landmarks_px]
        bbox = make_square_bbox(min(xs), min(ys), max(xs), max(ys), w, h)
        return bbox, landmarks_px

    def close(self):
        if self.detector is not None and hasattr(self.detector, "close"):
            self.detector.close()


def extract_target_and_preview(
    clean_rgb: np.ndarray,
    use_center_roi: bool,
    roi_ratio: float,
    show_skeleton: bool,
    tracker: MediaPipeHandTracker | None = None,
    skip_crop: bool = False,
):
    annotated = clean_rgb.copy()

    if skip_crop:
        return clean_rgb, annotated, "Full Image"

    if use_center_roi:
        target_crop, (x1, y1, x2, y2) = crop_center_roi(clean_rgb, roi_ratio)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 84, 154), 4)
        return target_crop, annotated, "Center ROI"

    own_tracker = False
    if tracker is None:
        tracker = MediaPipeHandTracker(static_image_mode=True, min_conf=0.4)
        own_tracker = True

    bbox, landmarks_px = tracker.detect(clean_rgb)
    if own_tracker:
        tracker.close()

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            target_crop = crop_with_soft_background(clean_rgb, bbox, landmarks_px)
            if show_skeleton and landmarks_px is not None:
                draw_hand_skeleton(annotated, landmarks_px, is_bgr=False)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (245, 130, 32), 4)
            return target_crop, annotated, "MediaPipe Hand"

    return clean_rgb, annotated, "Full Frame (No Hand)"


# ==========================================
# 4. PREPROCESSING & INFERENSI CNN CEPAT
# ==========================================
def preprocess_for_model(
    img: np.ndarray,
    is_bgr: bool = False,
    use_clahe: bool = True,
    target_size: tuple = (200, 200),
):
    if len(img.shape) == 3:
        code = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        gray = cv2.cvtColor(img, code)
    else:
        gray = img.copy()

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    brightness_mean = float(np.mean(resized))
    contrast_std = float(np.std(resized))

    tensor = resized.astype(np.float32)
    tensor = np.expand_dims(tensor, axis=-1)
    tensor = np.expand_dims(tensor, axis=0)
    return tensor, resized, brightness_mean, contrast_std


def predict_single(
    model,
    class_names: list,
    img: np.ndarray,
    is_bgr: bool = False,
    use_clahe: bool = True,
):
    start_t = time.perf_counter()
    tensor, gray_200, brightness, contrast = preprocess_for_model(
        img, is_bgr=is_bgr, use_clahe=use_clahe
    )

    with MODEL_INFER_LOCK:
        preds = model(tensor, training=False)
        probs = preds.numpy()[0] if hasattr(preds, "numpy") else np.array(preds)[0]

    latency_ms = (time.perf_counter() - start_t) * 1000.0

    top_indices = np.argsort(probs)[::-1][:3]
    top_3 = [(class_names[i], float(probs[i])) for i in top_indices]
    best_label, best_conf = top_3[0]

    return {
        "label": best_label,
        "confidence": best_conf,
        "top_3": top_3,
        "latency_ms": latency_ms,
        "brightness": brightness,
        "contrast": contrast,
        "gray_200": gray_200,
    }


def append_inference_log(
    mode: str,
    result: dict,
    ref_brightness: float,
    drift_threshold: float,
):
    drift_delta = abs(result["brightness"] - ref_brightness)
    is_drift = drift_delta > drift_threshold

    row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "mode": mode,
                "predicted_label": result["label"],
                "confidence": round(result["confidence"], 4),
                "latency_ms": round(result["latency_ms"], 2),
                "brightness_mean": round(result["brightness"], 2),
                "contrast_std": round(result["contrast"], 2),
                "drift_status": "DRIFT_WARNING" if is_drift else "NORMAL",
            }
        ]
    )
    header = not LOG_FILE.exists()
    row.to_csv(LOG_FILE, mode="a", header=header, index=False)


# ==========================================
# 5. VIDEO PROCESSOR + SENTENCE BUILDER
# ==========================================
if WEBRTC_AVAILABLE:
    class ASLVideoProcessor(VideoProcessorBase):
        def __init__(
            self,
            model,
            class_names,
            use_clahe=True,
            use_center_roi=False,
            roi_ratio=0.65,
            show_skeleton=True,
            live_predict=True,
            hold_seconds=1.2,
            conf_threshold=0.70,
        ):
            self.model = model
            self.class_names = class_names
            self.use_clahe = use_clahe
            self.use_center_roi = use_center_roi
            self.roi_ratio = roi_ratio
            self.show_skeleton = show_skeleton
            self.live_predict = live_predict
            self.hold_seconds = hold_seconds
            self.conf_threshold = conf_threshold

            self._lock = threading.Lock()
            self._latest_result = None
            self._latest_clean_frame = None
            self._frame_counter = 0

            self.sentence = ""
            self.last_committed_label = None
            self.candidate_label = None
            self.candidate_start_time = None
            self.neutral_start_time = None
            self.hold_progress = 0.0
            self.builder_status = "Siap menerima gestur"

            self.tracker = MediaPipeHandTracker(static_image_mode=False, min_conf=0.5)

        def get_latest_result(self):
            with self._lock:
                return self._latest_result

        def get_latest_clean_frame(self):
            with self._lock:
                return None if self._latest_clean_frame is None else self._latest_clean_frame.copy()

        def get_sentence_state(self):
            with self._lock:
                return {
                    "sentence": self.sentence,
                    "locked_label": self.last_committed_label,
                    "hold_progress": self.hold_progress,
                    "status": self.builder_status,
                }

        def add_space_manual(self):
            with self._lock:
                self.sentence += " "
                self.last_committed_label = "space"

        def backspace_manual(self):
            with self._lock:
                self.sentence = self.sentence[:-1]
                self.last_committed_label = "del"

        def clear_sentence(self):
            with self._lock:
                self.sentence = ""
                self.last_committed_label = None
                self.candidate_label = None
                self.candidate_start_time = None
                self.hold_progress = 0.0
                self.builder_status = "Kalimat direset"

        def _handle_neutral_or_exit(self, now: float, reason: str):
            with self._lock:
                self.candidate_label = None
                self.candidate_start_time = None
                self.hold_progress = 0.0

                if self.neutral_start_time is None:
                    self.neutral_start_time = now

                elapsed_neutral = now - self.neutral_start_time
                if elapsed_neutral >= 0.35 and self.last_committed_label is not None:
                    self.last_committed_label = None
                    self.builder_status = "Reset kunci — siap untuk huruf berikutnya / ganda"
                elif self.last_committed_label is None:
                    self.builder_status = reason

        def _update_sentence_state(self, pred_label: str, confidence: float, now: float):
            norm_label = pred_label.strip()
            if norm_label.lower() == "nothing":
                self._handle_neutral_or_exit(now, "Gestur netral (nothing)")
                return

            with self._lock:
                self.neutral_start_time = None

                if confidence < self.conf_threshold:
                    self.candidate_label = None
                    self.candidate_start_time = None
                    self.hold_progress = 0.0
                    self.builder_status = f"Confidence rendah ({confidence*100:.0f}%)"
                    return

                if norm_label == self.last_committed_label:
                    self.candidate_label = None
                    self.candidate_start_time = None
                    self.hold_progress = 1.0
                    self.builder_status = (
                        f"Terkunci: '{norm_label}' (turunkan tangan / 'nothing' untuk huruf ganda)"
                    )
                    return

                if norm_label != self.candidate_label:
                    self.candidate_label = norm_label
                    self.candidate_start_time = now
                    self.hold_progress = 0.0
                    self.builder_status = f"Menahan '{norm_label}'..."
                    return

                elapsed = now - (self.candidate_start_time or now)
                self.hold_progress = min(1.0, elapsed / max(0.2, self.hold_seconds))

                if elapsed >= self.hold_seconds:
                    low = norm_label.lower()
                    if low == "space":
                        self.sentence += " "
                    elif low == "del":
                        self.sentence = self.sentence[:-1]
                    else:
                        self.sentence += norm_label

                    self.last_committed_label = norm_label
                    self.candidate_label = None
                    self.candidate_start_time = None
                    self.hold_progress = 1.0
                    self.builder_status = f"Tersimpan: '{norm_label}'"
                else:
                    self.builder_status = (
                        f"Menahan '{norm_label}' ({int(self.hold_progress * 100)}%)"
                    )

        def _draw_subtitle_bar(self, img_bgr: np.ndarray):
            h, w = img_bgr.shape[:2]
            with self._lock:
                current_sentence = self.sentence
                progress = self.hold_progress
                locked = self.last_committed_label

            bar_h = 46
            y_top = h - bar_h
            cv2.rectangle(img_bgr, (0, y_top), (w, h), (15, 23, 42), -1)

            if progress > 0:
                prog_color = (46, 204, 113) if locked else (32, 130, 245)
                cv2.rectangle(
                    img_bgr, (0, y_top - 4), (int(w * progress), y_top), prog_color, -1
                )

            display_text = f"Kalimat: {current_sentence}_"
            if len(display_text) > 48:
                display_text = "Kalimat: ..." + current_sentence[-42:] + "_"

            cv2.putText(
                img_bgr,
                display_text,
                (14, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        def recv(self, frame):
            img_bgr = frame.to_ndarray(format="bgr24")
            try:
                img_bgr = cv2.flip(img_bgr, 1)
                h, w = img_bgr.shape[:2]
                now = time.monotonic()
                self._frame_counter += 1

                clean_bgr = img_bgr.copy()
                with self._lock:
                    self._latest_clean_frame = clean_bgr

                if self.use_center_roi:
                    target_crop, (x1, y1, x2, y2) = crop_center_roi(clean_bgr, self.roi_ratio)
                    mode_tag = "Center ROI"
                    box_color = (154, 84, 0)
                else:
                    if self.tracker.detector is None:
                        cv2.rectangle(img_bgr, (14, 14), (470, 52), (30, 41, 59), -1)
                        cv2.putText(
                            img_bgr,
                            "MediaPipe belum terpasang (pip install mediapipe)",
                            (24, 38),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        if self.live_predict:
                            self._draw_subtitle_bar(img_bgr)
                        return VideoFrame.from_ndarray(img_bgr, format="bgr24")

                    img_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
                    bbox, landmarks_px = self.tracker.detect(img_rgb)

                    if bbox is None:
                        if self.live_predict:
                            self._handle_neutral_or_exit(now, "Tangan di luar frame (kunci direset)")
                        cv2.rectangle(img_bgr, (14, 14), (355, 50), (30, 41, 59), -1)
                        cv2.putText(
                            img_bgr,
                            "MediaPipe: Arahkan tangan ke kamera",
                            (24, 37),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                        if self.live_predict:
                            self._draw_subtitle_bar(img_bgr)
                        return VideoFrame.from_ndarray(img_bgr, format="bgr24")

                    x1, y1, x2, y2 = bbox
                    if (x2 - x1) <= 10 or (y2 - y1) <= 10:
                        return VideoFrame.from_ndarray(img_bgr, format="bgr24")

                    target_crop = crop_with_soft_background(clean_bgr, bbox, landmarks_px)
                    mode_tag = "MediaPipe"
                    box_color = (32, 130, 245)

                    if self.show_skeleton and landmarks_px is not None:
                        draw_hand_skeleton(img_bgr, landmarks_px, is_bgr=True)

                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), box_color, 3)

                if self.live_predict:
                    # Jalankan CNN setiap 3 frame (~10 FPS) agar antrean WebRTC tidak pernah menumpuk
                    cached_res = self.get_latest_result()
                    if cached_res is None or (self._frame_counter % 3 == 0):
                        res = predict_single(
                            self.model,
                            self.class_names,
                            target_crop,
                            is_bgr=True,
                            use_clahe=self.use_clahe,
                        )
                        with self._lock:
                            self._latest_result = res
                    else:
                        res = cached_res

                    self._update_sentence_state(res["label"], res["confidence"], now)

                    label_text = (
                        f"[{mode_tag}] {res['label']} ({res['confidence']*100:.1f}%) "
                        f"| {res['latency_ms']:.0f}ms"
                    )
                else:
                    label_text = f"[{mode_tag}] Siap Foto - Klik Ambil Foto & Prediksi"

                header_x2 = min(w, x1 + max(255, x2 - x1))
                header_y1 = max(0, y1 - 36)

                cv2.rectangle(img_bgr, (x1, header_y1), (header_x2, y1), box_color, -1)
                cv2.putText(
                    img_bgr,
                    label_text,
                    (x1 + 8, max(23, y1 - 11)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                if self.live_predict:
                    self._draw_subtitle_bar(img_bgr)

            except Exception as err:
                cv2.rectangle(img_bgr, (10, 10), (620, 46), (0, 0, 180), -1)
                cv2.putText(
                    img_bgr,
                    f"Frame warning: {str(err)[:65]}",
                    (18, 33),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            return VideoFrame.from_ndarray(img_bgr, format="bgr24")


# ==========================================
# 6. SIDEBAR PENGATURAN PIPELINE
# ==========================================
if "use_center_roi" not in st.session_state:
    st.session_state["use_center_roi"] = False
if "show_skeleton" not in st.session_state:
    st.session_state["show_skeleton"] = True


def _on_toggle_center_roi():
    st.session_state["show_skeleton"] = not st.session_state["use_center_roi"]


with st.sidebar:
    st.markdown("### MediaPipe & Preprocessing")
    use_center_roi = st.checkbox(
        "Gunakan Kotak Tengah Statis (Override MediaPipe)",
        key="use_center_roi",
        on_change=_on_toggle_center_roi,
        help="Nonaktif (default): kotak otomatis mengikuti tangan via MediaPipe. Aktif: kotak statis di tengah.",
    )
    show_skeleton = st.checkbox(
        "Tampilkan Rangka Tangan (21 Landmarks)",
        key="show_skeleton",
        disabled=use_center_roi,
        help="Otomatis nonaktif saat Kotak Tengah Statis aktif karena deteksi MediaPipe dilewati.",
    )
    use_clahe = st.checkbox(
        "Aktifkan CLAHE Preprocessing",
        value=True,
        help="Menyeimbangkan kontras pencahayaan lokal sebelum masuk ke CNN.",
    )
    roi_ratio = (
        st.slider(
            "Ukuran Kotak Tengah (%)",
            min_value=40,
            max_value=90,
            value=65,
            disabled=not use_center_roi,
        )
        / 100.0
    )

    if MEDIAPIPE_INSTALLED:
        mp_mode_label = "mp.solutions.hands" if MP_SOLUTIONS_AVAILABLE else "mp.tasks HandLandmarker"
        st.caption(f"Status MediaPipe: Aktif ({mp_mode_label})")
    else:
        st.warning("Library `mediapipe` belum terpasang di environment ini.")

    st.divider()
    st.markdown("### Sentence Builder (Video)")
    hold_seconds = st.slider(
        "Durasi Tahan Gestur (Detik)",
        min_value=0.5,
        max_value=2.5,
        value=1.2,
        step=0.1,
        help="Lama gestur ditahan sebelum huruf dikunci ke dalam kalimat.",
    )
    conf_threshold = (
        st.slider(
            "Minimum Confidence Huruf (%)",
            min_value=50,
            max_value=95,
            value=70,
            step=5,
        )
        / 100.0
    )

    st.divider()
    st.markdown("### Parameter Data Drift")
    ref_brightness = st.number_input(
        "Baseline Brightness Training (0-255)",
        min_value=0.0,
        max_value=255.0,
        value=127.0,
        step=5.0,
    )
    drift_threshold = st.slider(
        "Batas Toleransi Kecerahan",
        min_value=10.0,
        max_value=100.0,
        value=45.0,
    )

# ==========================================
# 7. HEADER UTAMA
# ==========================================
st.markdown(
    """
    <div class="hero-header">
        <div class="hero-badge">MediaPipe Hands + CNN 29-Class &bull; MLOps Pipeline</div>
        <h1>ASL Alphabet Recognition</h1>
        <p>Pelacakan Gestur Tangan Real-Time, Pembentuk Kalimat (Sentence Builder), dan Monitoring Data Drift</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_asl_model(MODEL_PATH)
class_names = load_class_names(CLASS_NAMES_PATH)

if model is None:
    st.error(
        f"File model tidak ditemukan di `{MODEL_PATH}`. "
        "Pastikan folder `saved_models/asl_best_model.keras` tersedia."
    )
    st.stop()

# ==========================================
# 8. TABS UTAMA
# ==========================================
tab_infer, tab_monitor = st.tabs(["Inference & Live Demo", "Monitoring & Data Drift"])

with tab_infer:
    mode_choice = st.radio(
        "Pilih Metode Input",
        ["Real-Time Webcam", "Camera Snapshot", "Batch Upload"],
        horizontal=True,
    )

    # ------------------------------------------
    # MODE 1: REAL-TIME WEBCAM + SENTENCE BUILDER
    # ------------------------------------------
    if mode_choice == "Real-Time Webcam":
        if not WEBRTC_AVAILABLE:
            st.warning(
                "Paket `streamlit-webrtc` belum terpasang. Jalankan `pip install streamlit-webrtc av`."
            )
        else:
            col_cam, col_side = st.columns([2.15, 1.15], gap="large")
            with col_cam:
                ctx = webrtc_streamer(
                    key="asl-realtime-webcam",
                    rtc_configuration={
                        "iceServers": [
                            {"urls": ["stun:stun.l.google.com:19302"]},
                            {"urls": ["stun:stun1.l.google.com:19302"]},
                        ]
                    },
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    video_processor_factory=lambda: ASLVideoProcessor(
                        model=model,
                        class_names=class_names,
                        use_clahe=use_clahe,
                        use_center_roi=use_center_roi,
                        roi_ratio=roi_ratio,
                        show_skeleton=show_skeleton,
                        live_predict=True,
                        hold_seconds=hold_seconds,
                        conf_threshold=conf_threshold,
                    ),
                    async_processing=True,
                )

                if ctx and ctx.video_processor:
                    ctx.video_processor.use_clahe = use_clahe
                    ctx.video_processor.use_center_roi = use_center_roi
                    ctx.video_processor.roi_ratio = roi_ratio
                    ctx.video_processor.show_skeleton = show_skeleton
                    ctx.video_processor.live_predict = True
                    ctx.video_processor.hold_seconds = hold_seconds
                    ctx.video_processor.conf_threshold = conf_threshold

            with col_side:
                def _render_sentence_widget():
                    if ctx and ctx.video_processor:
                        s_state = ctx.video_processor.get_sentence_state()
                        sentence_val = s_state["sentence"]
                        status_val = s_state["status"]
                        prog_val = s_state["hold_progress"]
                    else:
                        sentence_val = ""
                        status_val = "Klik START pada kamera untuk mulai"
                        prog_val = 0.0

                    display_html = sentence_val if sentence_val else "&nbsp;"
                    st.markdown(
                        f"""
                        <div class="sentence-box">
                            <div style="font-size:0.78rem; font-weight:700; color:#00549A; letter-spacing:0.04em;">
                                KALIMAT TERBENTUK (LIVE)
                            </div>
                            <div class="sentence-text">{display_html}</div>
                            <div style="font-size:0.82rem; color:#475569; margin-top:0.45rem;">
                                Status: <b>{status_val}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(prog_val)

                is_playing = bool(ctx and ctx.state and ctx.state.playing)
                if hasattr(st, "fragment") and is_playing:
                    @st.fragment(run_every=1.0)
                    def live_sentence_fragment():
                        _render_sentence_widget()

                    live_sentence_fragment()
                else:
                    _render_sentence_widget()

                b_col1, b_col2, b_col3 = st.columns(3)
                with b_col1:
                    if st.button("Spasi", use_container_width=True):
                        if ctx and ctx.video_processor:
                            ctx.video_processor.add_space_manual()
                with b_col2:
                    if st.button("Hapus 1", use_container_width=True):
                        if ctx and ctx.video_processor:
                            ctx.video_processor.backspace_manual()
                with b_col3:
                    if st.button("Reset", use_container_width=True):
                        if ctx and ctx.video_processor:
                            ctx.video_processor.clear_sentence()

                st.markdown(
                    """
                    <div class="info-card" style="margin-top:0.75rem;">
                        <h4 style="margin-top:0; margin-bottom:0.4rem; font-size:0.95rem;">Aturan Input Kalimat</h4>
                        <ul style="font-size:0.84rem; color:#334155; padding-left:1.1rem; margin-bottom:0;">
                            <li>Tahan 1 gestur hingga bar penuh untuk mengunci huruf (tidak akan <i>double</i> jika diam).</li>
                            <li>Turunkan tangan keluar frame atau bentuk <b>nothing</b> untuk mereset kunci sebelum membuat huruf ganda.</li>
                            <li>Gunakan gestur <b>space</b> untuk spasi dan <b>del</b> untuk menghapus 1 huruf.</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button("Simpan Prediksi Saat Ini ke Log", use_container_width=True):
                    if ctx and ctx.video_processor:
                        latest = ctx.video_processor.get_latest_result()
                        if latest is not None:
                            append_inference_log(
                                "realtime_webcam",
                                latest,
                                ref_brightness,
                                drift_threshold,
                            )
                            st.success(
                                f"Tersimpan ke log: {latest['label']} ({latest['confidence']*100:.1f}%)"
                            )
                        else:
                            st.warning("Belum ada tangan yang terdeteksi oleh MediaPipe.")
                    else:
                        st.warning("Klik START pada pemutar kamera terlebih dahulu.")

    # ------------------------------------------
    # MODE 2: CAMERA SNAPSHOT
    # ------------------------------------------
    elif mode_choice == "Camera Snapshot":
        col_snap, col_res = st.columns([1.35, 1], gap="large")

        with col_snap:
            def _reset_snapshot():
                st.session_state.pop("last_snapshot", None)

            def _reset_fallback_snapshot():
                st.session_state["cam_reset_key"] = st.session_state.get("cam_reset_key", 0) + 1
                st.session_state.pop("last_snapshot", None)

            if WEBRTC_AVAILABLE:
                ctx_snap = webrtc_streamer(
                    key="asl-snapshot-webcam",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration={
                        "iceServers": [
                            {"urls": ["stun:stun.l.google.com:19302"]},
                            {"urls": ["stun:stun1.l.google.com:19302"]},
                        ]
                    },
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    video_processor_factory=lambda: ASLVideoProcessor(
                        model=model,
                        class_names=class_names,
                        use_clahe=use_clahe,
                        use_center_roi=use_center_roi,
                        roi_ratio=roi_ratio,
                        show_skeleton=show_skeleton,
                        live_predict=False,
                    ),
                    async_processing=True,
                )

                if ctx_snap and ctx_snap.video_processor:
                    ctx_snap.video_processor.use_clahe = use_clahe
                    ctx_snap.video_processor.use_center_roi = use_center_roi
                    ctx_snap.video_processor.roi_ratio = roi_ratio
                    ctx_snap.video_processor.show_skeleton = show_skeleton
                    ctx_snap.video_processor.live_predict = False

                if st.button("Ambil Foto & Prediksi", use_container_width=True):
                    if ctx_snap and ctx_snap.video_processor:
                        clean_bgr = ctx_snap.video_processor.get_latest_clean_frame()
                        if clean_bgr is not None:
                            clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
                            target_img, annotated_rgb, detect_label = extract_target_and_preview(
                                clean_rgb=clean_rgb,
                                use_center_roi=use_center_roi,
                                roi_ratio=roi_ratio,
                                show_skeleton=show_skeleton,
                            )
                            res = predict_single(
                                model,
                                class_names,
                                target_img,
                                is_bgr=False,
                                use_clahe=use_clahe,
                            )
                            append_inference_log(
                                "camera_snapshot", res, ref_brightness, drift_threshold
                            )
                            st.session_state["last_snapshot"] = {
                                "res": res,
                                "annotated_rgb": annotated_rgb,
                                "detect_label": detect_label,
                            }
                        else:
                            st.warning("Frame kamera belum siap. Tunggu sebentar lalu coba lagi.")
                    else:
                        st.warning("Klik START pada kamera terlebih dahulu sebelum mengambil foto.")

                if st.session_state.get("last_snapshot") is not None:
                    st.button(
                        "Hapus Foto & Reset Hasil",
                        use_container_width=True,
                        key="reset_cam_snapshot",
                        on_click=_reset_snapshot,
                    )
            else:
                if "cam_reset_key" not in st.session_state:
                    st.session_state["cam_reset_key"] = 0

                camera_photo = st.camera_input(
                    "Ambil gambar dari kamera",
                    key=f"cam_input_{st.session_state['cam_reset_key']}",
                )
                if camera_photo is not None and st.button("Prediksi Foto", use_container_width=True):
                    pil_img = Image.open(camera_photo).convert("RGB")
                    clean_rgb = cv2.flip(np.array(pil_img), 1)
                    target_img, annotated_rgb, detect_label = extract_target_and_preview(
                        clean_rgb=clean_rgb,
                        use_center_roi=use_center_roi,
                        roi_ratio=roi_ratio,
                        show_skeleton=show_skeleton,
                    )
                    res = predict_single(
                        model,
                        class_names,
                        target_img,
                        is_bgr=False,
                        use_clahe=use_clahe,
                    )
                    append_inference_log(
                        "camera_snapshot", res, ref_brightness, drift_threshold
                    )
                    st.session_state["last_snapshot"] = {
                        "res": res,
                        "annotated_rgb": annotated_rgb,
                        "detect_label": detect_label,
                    }

                if camera_photo is not None or st.session_state.get("last_snapshot") is not None:
                    st.button(
                        "Hapus Foto & Reset Hasil",
                        use_container_width=True,
                        key="reset_cam_fallback",
                        on_click=_reset_fallback_snapshot,
                    )

        with col_res:
            snap_data = st.session_state.get("last_snapshot")
            if snap_data is not None:
                res = snap_data["res"]
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="font-size:0.78rem; font-weight:700; color:#64748B; letter-spacing:0.04em;">
                            HASIL PREDIKSI SNAPSHOT ({snap_data['detect_label'].upper()})
                        </div>
                        <div class="result-letter">{res['label']}</div>
                        <div style="margin-top:0.55rem;">
                            <span class="pill-tag">Confidence: {res['confidence']*100:.2f}%</span>
                            <span class="pill-tag-orange">Latensi: {res['latency_ms']:.1f} ms</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Top-3 Probabilitas:**")
                for lbl, prob in res["top_3"]:
                    st.progress(prob, text=f"{lbl} ({prob*100:.2f}%)")

                prev_col1, prev_col2 = st.columns(2)
                with prev_col1:
                    st.image(
                        res["gray_200"],
                        caption="Crop Input CNN (200x200)",
                        use_container_width=True,
                    )
                with prev_col2:
                    st.image(
                        snap_data["annotated_rgb"],
                        caption=f"Hasil Capture ({snap_data['detect_label']})",
                        use_container_width=True,
                    )
            else:
                guide_text = (
                    "<b>Kotak Tengah Statis</b> sedang aktif. Klik <b>START</b> pada kamera, arahkan tangan ke kotak biru, lalu tekan <b>Ambil Foto & Prediksi</b>."
                    if use_center_roi
                    else "<b>MediaPipe Hand Tracking</b> sedang aktif. Klik <b>START</b> pada kamera, kotak oranye akan mengikuti tangan Anda secara langsung sebelum foto diambil."
                )
                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4 style="margin-top:0; margin-bottom:0.4rem;">Siap Mengambil Foto</h4>
                        <p style="font-size:0.88rem; color:#334155; margin-bottom:0;">
                            Tampilan kamera sudah di-mirror otomatis. {guide_text}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------
    # MODE 3: BATCH UPLOAD
    # ------------------------------------------
    else:
        skip_batch_crop = st.checkbox(
            "Lewati auto-crop (gunakan jika file dataset sudah terpotong 200x200)",
            value=False,
            help="Secara bawaan mengikuti pengaturan kotak MediaPipe / Kotak Tengah di sidebar.",
        )
        uploaded_files = st.file_uploader(
            "Pilih satu atau beberapa file gambar (JPG, PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Jalankan Prediksi Batch", use_container_width=True):
            batch_records = []
            cols = st.columns(min(4, len(uploaded_files)))
            batch_tracker = (
                MediaPipeHandTracker(static_image_mode=True, min_conf=0.4)
                if (not skip_batch_crop and not use_center_roi)
                else None
            )

            for idx, up_file in enumerate(uploaded_files):
                pil_img = Image.open(up_file).convert("RGB")
                rgb_arr = np.array(pil_img)

                target_img, annotated_rgb, detect_label = extract_target_and_preview(
                    clean_rgb=rgb_arr,
                    use_center_roi=use_center_roi,
                    roi_ratio=roi_ratio,
                    show_skeleton=show_skeleton,
                    tracker=batch_tracker,
                    skip_crop=skip_batch_crop,
                )

                res = predict_single(
                    model,
                    class_names,
                    target_img,
                    is_bgr=False,
                    use_clahe=use_clahe,
                )
                append_inference_log(
                    "batch_upload", res, ref_brightness, drift_threshold
                )

                batch_records.append(
                    {
                        "File": up_file.name,
                        "Mode Deteksi": detect_label,
                        "Prediksi": res["label"],
                        "Confidence (%)": round(res["confidence"] * 100, 2),
                        "Latensi (ms)": round(res["latency_ms"], 2),
                        "Mean Brightness": round(res["brightness"], 1),
                    }
                )

                if idx < 8:
                    with cols[idx % len(cols)]:
                        st.image(annotated_rgb, use_container_width=True)
                        st.caption(
                            f"**{res['label']}** ({res['confidence']*100:.1f}%) • {detect_label}"
                        )

            if batch_tracker is not None:
                batch_tracker.close()

            df_batch = pd.DataFrame(batch_records)
            st.dataframe(df_batch, use_container_width=True)
            st.download_button(
                "Unduh Hasil CSV",
                data=df_batch.to_csv(index=False).encode("utf-8"),
                file_name="asl_batch_predictions.csv",
                mime="text/csv",
            )

# ==========================================
# 9. TAB MONITORING & DATA DRIFT
# ==========================================
with tab_monitor:
    if not LOG_FILE.exists():
        st.info(
            "Belum ada log inferensi tersimpan di `logs/inference_logs.csv`. "
            "Jalankan prediksi pada tab pertama untuk mulai mencatat metrik."
        )
    else:
        df_logs = pd.read_csv(LOG_FILE)

        total_req = len(df_logs)
        avg_latency = df_logs["latency_ms"].mean()
        avg_conf = df_logs["confidence"].mean() * 100
        drift_count = int((df_logs["drift_status"] == "DRIFT_WARNING").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Inferensi", f"{total_req}")
        m2.metric("Rata-Rata Latensi", f"{avg_latency:.1f} ms")
        m3.metric("Rata-Rata Confidence", f"{avg_conf:.1f}%")
        m4.metric(
            "Status Data Drift",
            f"{drift_count} Peringatan",
            delta="Cek Pencahayaan" if drift_count > 0 else "Normal",
            delta_color="inverse" if drift_count > 0 else "normal",
        )

        st.divider()
        col_chart1, col_chart2 = st.columns(2, gap="large")
        with col_chart1:
            st.markdown("**Distribusi Kelas Prediksi**")
            class_counts = df_logs["predicted_label"].value_counts()
            st.bar_chart(class_counts, color="#00549A")

        with col_chart2:
            st.markdown("**Tren Kecerahan Input vs Baseline Training**")
            drift_df = df_logs[["brightness_mean"]].copy()
            drift_df["baseline_training"] = ref_brightness
            st.line_chart(drift_df)

        st.markdown("**Log Inferensi Terbaru (`logs/inference_logs.csv`)**")
        st.dataframe(df_logs.iloc[::-1], use_container_width=True)

        if st.button("Reset Log Monitoring"):
            LOG_FILE.unlink(missing_ok=True)
            st.rerun()