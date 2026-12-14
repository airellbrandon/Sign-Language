import os
import glob
import json
import time
import urllib.request
from datetime import datetime
from collections import deque

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import tensorflow as tf

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except Exception:
    MEDIAPIPE_AVAILABLE = False

try:
    import av
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
    WEBRTC_AVAILABLE = True
except Exception:
    WEBRTC_AVAILABLE = False
    VideoProcessorBase = object


# ==============================================================================
# 1. KONFIGURASI HALAMAN & PATH ASSET
# ==============================================================================
st.set_page_config(
    page_title="ASL Alphabet MLOps Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space",
]

RTC_CONFIGURATION = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def resolve_asset_path(candidates, patterns):
    for path in candidates:
        if os.path.exists(path):
            return path
    for pattern in patterns:
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            return matches[0]
    return None


# ==============================================================================
# 2. CUSTOM CSS (HIGH-CONTRAST BLUE, ORANGE & WHITE)
# ==============================================================================
st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f7fb;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b2545 0%, #13315c 100%);
        color: #ffffff;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #f8fafc !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0b5ed7 0%, #083d8c 65%, #ea580c 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 8px 20px rgba(11, 94, 215, 0.18);
    }
    .hero-banner h2 {
        margin: 0 0 0.25rem 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.92rem;
        color: #e2e8f0;
    }
    .result-card {
        background: #ffffff;
        border-left: 6px solid #f97316;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }
    .result-subtitle {
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #64748b;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .result-letter {
        font-size: 2.8rem;
        font-weight: 800;
        color: #0b5ed7;
        line-height: 1.1;
        margin-bottom: 0.55rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .pill-blue {
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .pill-orange {
        background: #fff7ed;
        color: #c2410c;
        border: 1px solid #fed7aa;
        padding: 0.25rem 0.65rem;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .sentence-box {
        background: #ffffff;
        border: 2px solid #0b5ed7;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        min-height: 76px;
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #0f172a;
        box-shadow: 0 4px 12px rgba(11, 94, 215, 0.08);
        margin-bottom: 0.75rem;
        word-break: break-word;
    }
    div.stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.18s ease;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0b5ed7 0%, #094db1 100%);
        border: none;
        color: #ffffff;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 3. LOAD MODEL CNN, CLASS NAMES & MEDIAPIPE HANDLANDMARKER
# ==============================================================================
@st.cache_resource
def load_cnn_and_classes():
    model_path = resolve_asset_path(
        candidates=[
            "models/asl_cnn_model.keras",
            "models/asl_cnn_model.h5",
            "models/best_model.keras",
            "models/best_model.h5",
            "asl_cnn_model.keras",
            "asl_cnn_model.h5",
        ],
        patterns=["**/*.keras", "**/*.h5"],
    )
    if model_path is None:
        st.error(
            "File model CNN (.keras atau .h5) tidak ditemukan di repository. "
            "Pastikan file model sudah di-push ke folder models/ atau root project."
        )
        st.stop()

    model = tf.keras.models.load_model(model_path, compile=False)

    class_path = resolve_asset_path(
        candidates=[
            "models/class_names.json",
            "class_names.json",
            "models/labels.json",
            "labels.json",
        ],
        patterns=["**/*class*.json", "**/*label*.json"],
    )
    class_names = DEFAULT_CLASSES
    if class_path and os.path.exists(class_path):
        with open(class_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list) and len(loaded) > 0:
            class_names = [str(x) for x in loaded]
        elif isinstance(loaded, dict) and len(loaded) > 0:
            class_names = [str(loaded[str(i)]) for i in range(len(loaded))]

    return model, class_names, model_path


@st.cache_resource
def load_hand_landmarker():
    if not MEDIAPIPE_AVAILABLE:
        return None

    task_path = resolve_asset_path(
        candidates=[
            "models/hand_landmarker.task",
            "hand_landmarker.task",
        ],
        patterns=["**/*.task"],
    )
    if task_path is None:
        os.makedirs("models", exist_ok=True)
        task_path = "models/hand_landmarker.task"
        try:
            url = (
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )
            urllib.request.urlretrieve(url, task_path)
        except Exception:
            return None

    try:
        base_options = mp_python.BaseOptions(model_asset_path=task_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        return mp_vision.HandLandmarker.create_from_options(options)
    except Exception:
        return None


model, class_names, loaded_model_path = load_cnn_and_classes()
hand_landmarker = load_hand_landmarker()


# ==============================================================================
# 4. FUNGSI PREPROCESSING, DETEKSI TANGAN, INFERENSI & LOGGING
# ==============================================================================
def draw_hand_annotations(rgb_img, landmarks, bbox, show_skeleton=True):
    annotated = rgb_img.copy()
    h, w, _ = annotated.shape
    x1, y1, x2, y2 = bbox
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (249, 115, 22), 2)

    if show_skeleton and landmarks is not None:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(pts) and end_idx < len(pts):
                cv2.line(annotated, pts[start_idx], pts[end_idx], (14, 165, 233), 2)
        for px, py in pts:
            cv2.circle(annotated, (px, py), 3, (249, 115, 22), -1)

    return annotated


def extract_target_and_preview(
    clean_rgb,
    use_center_roi=True,
    roi_ratio=0.65,
    show_skeleton=True,
):
    h, w, _ = clean_rgb.shape
    annotated_rgb = clean_rgb.copy()

    # 1. Coba deteksi tangan dengan MediaPipe HandLandmarker
    if hand_landmarker is not None:
        try:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(clean_rgb),
            )
            detection = hand_landmarker.detect(mp_image)
            if detection.hand_landmarks:
                landmarks = detection.hand_landmarks[0]
                xs = [lm.x * w for lm in landmarks]
                ys = [lm.y * h for lm in landmarks]

                box_w = max(xs) - min(xs)
                box_h = max(ys) - min(ys)
                side = int(max(box_w, box_h) * 1.45)
                cx = int((min(xs) + max(xs)) / 2)
                cy = int((min(ys) + max(ys)) / 2)

                x1 = max(0, cx - side // 2)
                y1 = max(0, cy - side // 2)
                x2 = min(w, cx + side // 2)
                y2 = min(h, cy + side // 2)

                if (x2 - x1) > 20 and (y2 - y1) > 20:
                    crop_rgb = clean_rgb[y1:y2, x1:x2]
                    annotated_rgb = draw_hand_annotations(
                        clean_rgb, landmarks, (x1, y1, x2, y2), show_skeleton=show_skeleton
                    )
                    return crop_rgb, annotated_rgb, "MediaPipe Hand"
        except Exception:
            pass

    # 2. Fallback: Center ROI jika diaktifkan
    if use_center_roi:
        side = int(min(h, w) * float(roi_ratio))
        cx, cy = w // 2, h // 2
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, cx + side // 2)
        y2 = min(h, cy + side // 2)

        crop_rgb = clean_rgb[y1:y2, x1:x2]
        cv2.rectangle(annotated_rgb, (x1, y1), (x2, y2), (11, 94, 215), 2)
        return crop_rgb, annotated_rgb, "Center ROI (No Hand)"

    # 3. Fallback: Full Frame
    return clean_rgb, annotated_rgb, "Full Frame (No Hand)"


def predict_single(model, class_names, target_img, is_bgr=False, use_clahe=True):
    t0 = time.perf_counter()

    if target_img is None or target_img.size == 0:
        return {
            "label": "nothing",
            "confidence": 0.0,
            "latency_ms": 0.0,
            "top3": [("nothing", 0.0)],
            "brightness": 0.0,
            "crop_preview": np.zeros((200, 200), dtype=np.uint8),
        }

    if len(target_img.shape) == 3:
        gray = cv2.cvtColor(
            target_img, cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        )
    else:
        gray = target_img.copy()

    brightness = float(np.mean(gray))

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    target_h = input_shape[1] or 200
    target_w = input_shape[2] or 200
    target_c = input_shape[3] or 1

    resized_gray = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    norm = resized_gray.astype(np.float32) / 255.0

    if target_c == 1:
        tensor_in = np.expand_dims(norm, axis=(0, -1))
    else:
        rgb_norm = np.stack([norm, norm, norm], axis=-1)
        tensor_in = np.expand_dims(rgb_norm, axis=0)

    probs = model(tf.convert_to_tensor(tensor_in), training=False).numpy()[0]

    # Pastikan probabilitas ter-normalisasi jika output model berupa logits
    if np.min(probs) < 0.0 or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
        exp_p = np.exp(probs - np.max(probs))
        probs = exp_p / np.sum(exp_p)

    top_indices = np.argsort(probs)[::-1][:3]
    top3 = []
    for idx in top_indices:
        lbl = class_names[idx] if idx < len(class_names) else f"Class_{idx}"
        top3.append((lbl, float(probs[idx]) * 100.0))

    best_label, best_conf = top3[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    preview_200 = cv2.resize(resized_gray, (200, 200), interpolation=cv2.INTER_AREA)

    return {
        "label": best_label,
        "confidence": best_conf,
        "latency_ms": latency_ms,
        "top3": top3,
        "brightness": brightness,
        "crop_preview": preview_200,
    }


def append_inference_log(source, res, ref_brightness, drift_threshold):
    if "inference_logs" not in st.session_state:
        st.session_state["inference_logs"] = []

    diff = abs(res["brightness"] - float(ref_brightness))
    is_drift = diff > float(drift_threshold)

    st.session_state["inference_logs"].append(
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": source,
            "prediction": res["label"],
            "confidence": round(res["confidence"], 2),
            "latency_ms": round(res["latency_ms"], 1),
            "brightness": round(res["brightness"], 2),
            "drift_delta": round(diff, 2),
            "drift_alert": is_drift,
        }
    )
    if len(st.session_state["inference_logs"]) > 500:
        st.session_state["inference_logs"] = st.session_state["inference_logs"][-500:]


# ==============================================================================
# 5. WEBRTC VIDEO PROCESSOR (DENGAN FRAME SKIPPING)
# ==============================================================================
class ASLVideoProcessor(VideoProcessorBase):
    def __init__(
        self,
        model,
        class_names,
        use_clahe=True,
        use_center_roi=True,
        roi_ratio=0.65,
        show_skeleton=True,
        live_predict=True,
    ):
        self.model = model
        self.class_names = class_names
        self.use_clahe = use_clahe
        self.use_center_roi = use_center_roi
        self.roi_ratio = roi_ratio
        self.show_skeleton = show_skeleton
        self.live_predict = live_predict

        self.frame_count = 0
        self.skip_interval = 3
        self.latest_clean_bgr = None
        self.last_res = None
        self.last_detect_label = "Menunggu..."

    def get_latest_clean_frame(self):
        return self.latest_clean_bgr

    def get_latest_prediction(self):
        return self.last_res

    def recv(self, frame):
        img_bgr = frame.to_ndarray(format="bgr24")
        mirrored_bgr = cv2.flip(img_bgr, 1)
        self.latest_clean_bgr = mirrored_bgr.copy()

        # Mode Camera Snapshot tidak perlu menjalankan CNN setiap frame
        if not self.live_predict:
            display_bgr = mirrored_bgr
            if self.use_center_roi:
                h, w, _ = display_bgr.shape
                side = int(min(h, w) * float(self.roi_ratio))
                x1, y1 = (w - side) // 2, (h - side) // 2
                cv2.rectangle(display_bgr, (x1, y1), (x1 + side, y1 + side), (11, 94, 215), 2)
            return av.VideoFrame.from_ndarray(display_bgr, format="bgr24")

        # Mode Real-Time Webcam: jalankan inferensi setiap 3 frame sekali
        self.frame_count += 1
        if self.frame_count % self.skip_interval == 0 or self.last_res is None:
            clean_rgb = cv2.cvtColor(mirrored_bgr, cv2.COLOR_BGR2RGB)
            target_img, annotated_rgb, detect_label = extract_target_and_preview(
                clean_rgb=clean_rgb,
                use_center_roi=self.use_center_roi,
                roi_ratio=self.roi_ratio,
                show_skeleton=self.show_skeleton,
            )
            res = predict_single(
                self.model,
                self.class_names,
                target_img,
                is_bgr=False,
                use_clahe=self.use_clahe,
            )
            self.last_res = res
            self.last_detect_label = detect_label
            display_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        else:
            display_bgr = mirrored_bgr

        # Overlay hasil prediksi langsung di video stream
        if self.last_res is not None:
            banner_text = (
                f"{self.last_res['label']} ({self.last_res['confidence']:.1f}%) "
                f"| {self.last_res['latency_ms']:.0f} ms"
            )
            cv2.rectangle(display_bgr, (10, 10), (360, 48), (11, 37, 69), -1)
            cv2.putText(
                display_bgr,
                banner_text,
                (18, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (249, 115, 22),
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(display_bgr, format="bgr24")


# ==============================================================================
# 6. SIDEBAR PARAMETER & STATUS
# ==============================================================================
with st.sidebar:
    st.markdown("### Preprocessing & Deteksi")
    use_clahe = st.checkbox("Aktifkan CLAHE (Kontras)", value=True)
    use_center_roi = st.checkbox("Gunakan Kotak Tengah (ROI)", value=True)
    show_skeleton = st.checkbox("Tampilkan Skeleton Tangan", value=True)
    roi_percent = st.slider("Ukuran Kotak Tengah (%)", min_value=30, max_value=95, value=65, step=5)
    roi_ratio = roi_percent / 100.0

    if hand_landmarker is not None:
        st.caption("Status MediaPipe: Aktif (mp.tasks HandLandmarker)")
    else:
        st.caption("Status MediaPipe: Fallback Center ROI")

    st.markdown("---")
    st.markdown("### Sentence Builder (Video)")
    hold_duration = st.slider(
        "Durasi Tahan Gestur (Detik)", min_value=0.4, max_value=3.0, value=1.2, step=0.1
    )
    min_conf_percent = st.slider(
        "Minimum Confidence Huruf (%)", min_value=40, max_value=95, value=70, step=5
    )

    st.markdown("---")
    st.markdown("### Parameter Data Drift")
    ref_brightness = st.number_input(
        "Baseline Brightness Training (0-255)",
        min_value=0.0,
        max_value=255.0,
        value=127.0,
        step=1.0,
    )
    drift_threshold = st.slider(
        "Batas Toleransi Kecerahan", min_value=10.0, max_value=100.0, value=45.0, step=1.0
    )


# ==============================================================================
# 7. HEADER UTAMA & NAVIGASI TAB
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <h2>🤟 ASL Alphabet Real-Time Recognition & MLOps Dashboard</h2>
        <p>Deteksi Bahasa Isyarat Amerika (29 Kelas) dengan MediaPipe HandLandmarker, CNN, & Monitoring Data Drift</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_demo, tab_monitor = st.tabs(["Inference & Live Demo", "Monitoring & Data Drift"])


# ==============================================================================
# TAB 1: INFERENCE & LIVE DEMO
# ==============================================================================
with tab_demo:
    input_mode = st.radio(
        "Pilih Metode Input",
        options=["Real-Time Webcam", "Camera Snapshot", "Batch Upload"],
        horizontal=True,
    )

    # --------------------------------------------------------------------------
    # MODE A: REAL-TIME WEBCAM
    # --------------------------------------------------------------------------
    if input_mode == "Real-Time Webcam":
        if "built_sentence" not in st.session_state:
            st.session_state["built_sentence"] = ""
        if "hold_char" not in st.session_state:
            st.session_state["hold_char"] = None
        if "hold_start" not in st.session_state:
            st.session_state["hold_start"] = None
        if "last_committed_char" not in st.session_state:
            st.session_state["last_committed_char"] = None

        col_vid, col_sb = st.columns([1.25, 1.0], gap="large")

        with col_vid:
            if WEBRTC_AVAILABLE:
                ctx_live = webrtc_streamer(
                    key="asl-live-webcam",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIGURATION,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 480}, "height": {"ideal": 360}},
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
                    ),
                    async_processing=True,
                )

                if ctx_live and ctx_live.video_processor:
                    ctx_live.video_processor.use_clahe = use_clahe
                    ctx_live.video_processor.use_center_roi = use_center_roi
                    ctx_live.video_processor.roi_ratio = roi_ratio
                    ctx_live.video_processor.show_skeleton = show_skeleton
                    ctx_live.video_processor.live_predict = True

                if st.button("Ambil Foto & Prediksi", use_container_width=True, key="live_snap_btn"):
                    if ctx_live and ctx_live.video_processor:
                        clean_bgr = ctx_live.video_processor.get_latest_clean_frame()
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
                                "live_webcam_snapshot", res, ref_brightness, drift_threshold
                            )
                            st.session_state["last_snapshot"] = {
                                "res": res,
                                "annotated_rgb": annotated_rgb,
                                "detect_label": detect_label,
                            }
                        else:
                            st.warning("Frame kamera belum siap. Tunggu sebentar lalu coba lagi.")
                    else:
                        st.warning("Klik START pada kamera terlebih dahulu.")

                if st.session_state.get("last_snapshot") is not None:
                    if st.button("Hapus Foto & Reset Hasil", use_container_width=True, key="reset_live_snapshot"):
                        st.session_state.pop("last_snapshot", None)
                        st.rerun()
            else:
                st.error("Library `streamlit-webrtc` tidak tersedia di environment ini.")

        with col_sb:
            st.markdown("#### Sentence Builder")
            st.markdown(
                f'<div class="sentence-box">{st.session_state["built_sentence"] or "&nbsp;"}</div>',
                unsafe_allow_html=True,
            )

            btn_c1, btn_c2, btn_c3 = st.columns(3)
            with btn_c1:
                if st.button("Spasi", use_container_width=True):
                    st.session_state["built_sentence"] += " "
                    st.rerun()
            with btn_c2:
                if st.button("Hapus 1 Huruf", use_container_width=True):
                    st.session_state["built_sentence"] = st.session_state["built_sentence"][:-1]
                    st.rerun()
            with btn_c3:
                if st.button("Reset Kalimat", use_container_width=True):
                    st.session_state["built_sentence"] = ""
                    st.session_state["last_committed_char"] = None
                    st.rerun()

            if WEBRTC_AVAILABLE and ctx_live and ctx_live.state.playing and ctx_live.video_processor:
                live_res = ctx_live.video_processor.get_latest_prediction()
                if live_res is not None:
                    lbl = live_res["label"]
                    conf = live_res["confidence"]
                    if lbl != "nothing" and conf >= float(min_conf_percent):
                        now = time.time()
                        if st.session_state["hold_char"] != lbl:
                            st.session_state["hold_char"] = lbl
                            st.session_state["hold_start"] = now
                        else:
                            elapsed = now - (st.session_state["hold_start"] or now)
                            progress = min(1.0, elapsed / float(hold_duration))
                            st.progress(
                                progress,
                                text=f"Menahan huruf '{lbl}' ({conf:.1f}%): {elapsed:.1f}s / {hold_duration:.1f}s",
                            )
                            if elapsed >= float(hold_duration) and st.session_state["last_committed_char"] != lbl:
                                if lbl == "space":
                                    st.session_state["built_sentence"] += " "
                                elif lbl == "del":
                                    st.session_state["built_sentence"] = st.session_state["built_sentence"][:-1]
                                else:
                                    st.session_state["built_sentence"] += lbl
                                st.session_state["last_committed_char"] = lbl
                                st.session_state["hold_start"] = now
                                append_inference_log(
                                    "sentence_builder", live_res, ref_brightness, drift_threshold
                                )
                    else:
                        st.session_state["hold_char"] = None
                        st.session_state["hold_start"] = None
                        st.session_state["last_committed_char"] = None

            # Jika user menekan "Ambil Foto & Prediksi" saat di mode Real-Time Webcam
            snap = st.session_state.get("last_snapshot")
            if snap is not None:
                res = snap["res"]
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-subtitle">HASIL PREDIKSI SNAPSHOT ({snap['detect_label']})</div>
                        <div class="result-letter">{res['label']}</div>
                        <div class="pill-row">
                            <span class="pill-blue">Confidence: {res['confidence']:.2f}%</span>
                            <span class="pill-orange">Latensi: {res['latency_ms']:.1f} ms</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.image(res["crop_preview"], caption="Crop Input CNN (200x200)", use_container_width=True)
                with img_c2:
                    st.image(snap["annotated_rgb"], caption=f"Hasil Capture ({snap['detect_label']})", use_container_width=True)

    # --------------------------------------------------------------------------
    # MODE B: CAMERA SNAPSHOT
    # --------------------------------------------------------------------------
    elif input_mode == "Camera Snapshot":
        col_snap, col_res = st.columns([1.15, 1.0], gap="large")

        with col_snap:
            if WEBRTC_AVAILABLE:
                ctx_snap = webrtc_streamer(
                    key="asl-snapshot-webcam",
                    mode=WebRtcMode.SENDRECV,
                    rtc_configuration=RTC_CONFIGURATION,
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

                if st.button("Ambil Foto & Prediksi", type="primary", use_container_width=True):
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
                    if st.button("Hapus Foto & Reset Hasil", use_container_width=True, key="reset_cam_snapshot"):
                        st.session_state.pop("last_snapshot", None)
                        st.rerun()
            else:
                if "cam_reset_key" not in st.session_state:
                    st.session_state["cam_reset_key"] = 0

                camera_photo = st.camera_input(
                    "Ambil gambar dari kamera",
                    key=f"cam_input_{st.session_state['cam_reset_key']}",
                )
                if camera_photo is not None and st.button("Prediksi Foto", type="primary", use_container_width=True):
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
                    if st.button("Hapus Foto & Reset Hasil", use_container_width=True, key="reset_cam_fallback"):
                        st.session_state["cam_reset_key"] += 1
                        st.session_state.pop("last_snapshot", None)
                        st.rerun()

        with col_res:
            snap = st.session_state.get("last_snapshot")
            if snap is not None:
                res = snap["res"]
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-subtitle">HASIL PREDIKSI SNAPSHOT ({snap['detect_label']})</div>
                        <div class="result-letter">{res['label']}</div>
                        <div class="pill-row">
                            <span class="pill-blue">Confidence: {res['confidence']:.2f}%</span>
                            <span class="pill-orange">Latensi: {res['latency_ms']:.1f} ms</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Top-3 Probabilitas:**")
                for lbl, prob in res["top3"]:
                    st.progress(
                        min(1.0, max(0.0, prob / 100.0)),
                        text=f"{lbl} ({prob:.2f}%)",
                    )

                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.image(
                        res["crop_preview"],
                        caption="Crop Input CNN (200x200)",
                        use_container_width=True,
                    )
                with img_c2:
                    st.image(
                        snap["annotated_rgb"],
                        caption=f"Hasil Capture ({snap['detect_label']})",
                        use_container_width=True,
                    )
            else:
                st.info("Klik **START** pada kamera, posisikan tangan, lalu klik **Ambil Foto & Prediksi**.")

    # --------------------------------------------------------------------------
    # MODE C: BATCH UPLOAD
    # --------------------------------------------------------------------------
    elif input_mode == "Batch Upload":
        uploaded_files = st.file_uploader(
            "Unggah satu atau beberapa gambar gestur ASL (JPG/PNG/WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button("Prediksi Semua Gambar", type="primary"):
            batch_rows = []
            cols = st.columns(3)

            for idx, file in enumerate(uploaded_files):
                pil_img = Image.open(file).convert("RGB")
                rgb_arr = np.array(pil_img)
                target_img, annotated_rgb, detect_label = extract_target_and_preview(
                    clean_rgb=rgb_arr,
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
                append_inference_log("batch_upload", res, ref_brightness, drift_threshold)

                batch_rows.append(
                    {
                        "Nama File": file.name,
                        "Prediksi": res["label"],
                        "Confidence (%)": round(res["confidence"], 2),
                        "Latensi (ms)": round(res["latency_ms"], 1),
                        "Deteksi": detect_label,
                    }
                )

                with cols[idx % 3]:
                    st.image(
                        annotated_rgb,
                        caption=f"{file.name} → {res['label']} ({res['confidence']:.1f}%)",
                        use_container_width=True,
                    )

            st.markdown("#### Ringkasan Hasil Batch")
            st.dataframe(pd.DataFrame(batch_rows), use_container_width=True)


# ==============================================================================
# TAB 2: MONITORING & DATA DRIFT
# ==============================================================================
with tab_monitor:
    logs = st.session_state.get("inference_logs", [])

    if not logs:
        st.info("Belum ada riwayat inferensi. Lakukan prediksi pada tab **Inference & Live Demo** untuk melihat metrik & data drift.")
    else:
        df_logs = pd.DataFrame(logs)

        total_inf = len(df_logs)
        avg_conf = df_logs["confidence"].mean()
        avg_lat = df_logs["latency_ms"].mean()
        drift_count = int(df_logs["drift_alert"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Inferensi", f"{total_inf}")
        m2.metric("Rata-rata Confidence", f"{avg_conf:.2f}%")
        m3.metric("Rata-rata Latensi", f"{avg_lat:.1f} ms")
        m4.metric("Alert Data Drift", f"{drift_count}")

        latest_row = df_logs.iloc[-1]
        if latest_row["drift_alert"]:
            st.warning(
                f"Terdeteksi Data Drift pencahayaan! Brightness terbaru ({latest_row['brightness']:.1f}) "
                f"berbeda {latest_row['drift_delta']:.1f} dari baseline training ({ref_brightness:.1f})."
            )
        else:
            st.success(
                f"Kondisi pencahayaan normal (Brightness: {latest_row['brightness']:.1f}, "
                f"selisih {latest_row['drift_delta']:.1f} dari baseline {ref_brightness:.1f})."
            )

        chart_c1, chart_c2 = st.columns(2)
        with chart_c1:
            st.markdown("**Tren Brightness Input vs Baseline**")
            chart_df = df_logs[["brightness"]].copy()
            chart_df["baseline"] = float(ref_brightness)
            st.line_chart(chart_df)
        with chart_c2:
            st.markdown("**Tren Latensi Inferensi (ms)**")
            st.line_chart(df_logs[["latency_ms"]])

        st.markdown("#### Log Inferensi Terbaru")
        st.dataframe(df_logs.iloc[::-1], use_container_width=True)

        dl_c1, dl_c2 = st.columns([1, 1])
        with dl_c1:
            csv_data = df_logs.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Log Inferensi (CSV)",
                data=csv_data,
                file_name="asl_inference_logs.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl_c2:
            if st.button("Hapus Riwayat Log", use_container_width=True):
                st.session_state["inference_logs"] = []
                st.rerun()