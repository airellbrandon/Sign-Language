import os
import urllib.request
import cv2
import json
import time
import numpy as np
import keras
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from collections import deque

# ==============================================================================
# 1. KONFIGURASI UTAMA
# ==============================================================================
MODEL_PATH = "saved_models/asl_best_model.keras"
CLASS_NAMES_PATH = "saved_models/class_names.json"
HAND_TASK_PATH = "hand_landmarker.task"
HAND_TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

VIDEO_SOURCE = 0              # 0 untuk webcam, atau isi path file video (misal: "tes.mp4")
USE_RIGHT_HAND = True         # True = Tangan Kanan | False = Tangan Kiri (setelah kamera di-mirror)
USE_CLAHE = True              # Default ON untuk membantu pencahayaan (tekan 'E' untuk ON/OFF)

# Pengaturan Pembacaan & Ambang Batas Keyakinan
PREDICT_INTERVAL_SEC = 0.30   # Jeda antar prediksi CNN (detik) agar pembacaan tidak terlalu cepat
CONFIDENCE_THRESHOLD = 0.85   # Batas minimal keyakinan model (85%)
HOLD_DURATION_SEC    = 1.20   # Durasi tahan gestur sebelum huruf dikunci (detik)
COOLDOWN_SEC         = 1.00   # Jeda setelah huruf dikunci agar tidak terbaca ganda
SMOOTHING_WINDOW     = 4      # Jumlah pembacaan terakhir yang dirata-ratakan

# Pengaturan Framing & Skala Kotak Tangan
IMG_SIZE = 200
BBOX_PADDING_RATIO = 0.35     # Margin cukup agar ujung jari tidak terpotong
MIN_BOX_SIDE = 240            # Ukuran kotak minimal (piksel) agar skala stabil saat tangan mengepal

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

# ==============================================================================
# 2. MUAT MODEL CNN, KELAS, DAN MEDIAPIPE HAND LANDMARKER
# ==============================================================================
if not os.path.exists(HAND_TASK_PATH):
    print("Mengunduh model MediaPipe hand_landmarker.task...")
    urllib.request.urlretrieve(HAND_TASK_URL, HAND_TASK_PATH)
    print("Unduhan selesai.")

model = keras.models.load_model(MODEL_PATH)
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

base_options = mp_python.BaseOptions(model_asset_path=HAND_TASK_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.70,
    min_hand_presence_confidence=0.70,
    min_tracking_confidence=0.70
)
detector = vision.HandLandmarker.create_from_options(options)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# ==============================================================================
# 3. FUNGSI VISUALISASI LANDMARK, EKSTRAKSI ROI, & PREPROCESSING
# ==============================================================================
def draw_hand_skeleton(image, hand_landmarks):
    h, w, _ = image.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(image, points[start_idx], points[end_idx], (0, 255, 0), 2)
    for pt in points:
        cv2.circle(image, pt, 4, (0, 0, 255), -1)

def extract_hand_roi(frame, hand_landmarks, padding_ratio=0.35, min_side=240):
    h, w, _ = frame.shape
    x_coords = [lm.x * w for lm in hand_landmarks]
    y_coords = [lm.y * h for lm in hand_landmarks]

    x_min, x_max = min(x_coords), max(x_coords)
    y_min, y_max = min(y_coords), max(y_coords)

    box_w = x_max - x_min
    box_h = y_max - y_min

    # Kunci batas ukuran minimal kotak agar pose kepalan tangan tidak ter-zoom berlebihan
    side = max(box_w, box_h) * (1.0 + padding_ratio * 2)
    side = max(side, min_side)

    cx = (x_min + x_max) / 2.0
    # Geser titik pusat 12% ke bawah agar pangkal pergelangan tangan ikut masuk
    cy = ((y_min + y_max) / 2.0) + (box_h * 0.12)

    x1 = max(0, int(cx - side / 2.0))
    y1 = max(0, int(cy - side / 2.0))
    x2 = min(w, int(cx + side / 2.0))
    y2 = min(h, int(cy + side / 2.0))

    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)

def preprocess_roi(roi_bgr, reverse_horizontal=False, apply_clahe=True):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if reverse_horizontal:
        gray = cv2.flip(gray, 1)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    if apply_clahe:
        resized = clahe.apply(resized)
    tensor = np.expand_dims(resized, axis=(0, -1))
    return tensor, resized

# ==============================================================================
# 4. LOOP PEMBACAAN VIDEO / WEBCAM
# ==============================================================================
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    raise RuntimeError(f"Gagal membuka sumber video: {VIDEO_SOURCE}")

prob_buffer = deque(maxlen=SMOOTHING_WINDOW)
last_predict_time = 0.0
candidate_label = None
candidate_start_time = None
confirmed_label = "-"
confirmed_text = ""
last_confirm_time = 0.0

current_label = "Menunggu tangan..."
cnn_view = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

print("Kontrol Keyboard: [H] Ganti Tangan Kanan/Kiri | [E] Toggle Kontras CLAHE | [C] Hapus Teks | [Q] Keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video selesai atau frame tidak terbaca.")
        break

    # Mirror tampilan kamera agar natural seperti cermin & orientasi tangan sesuai
    frame = cv2.flip(frame, 1)

    now = time.time()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(mp_image)

    display_frame = frame.copy()
    progress_ratio = 0.0

    if results.hand_landmarks:
        hand_lms = results.hand_landmarks[0]
        draw_hand_skeleton(display_frame, hand_lms)

        roi, (x1, y1, x2, y2) = extract_hand_roi(
            frame, hand_lms, padding_ratio=BBOX_PADDING_RATIO, min_side=MIN_BOX_SIDE
        )

        if roi.size > 0:
            # Siapkan tensor input sekaligus perbarui preview 200x200 real-time
            input_tensor, cnn_view = preprocess_roi(
                roi, reverse_horizontal=USE_RIGHT_HAND, apply_clahe=USE_CLAHE
            )

            # Jalankan prediksi CNN sesuai jeda waktu (throttling)
            if (now - last_predict_time) >= PREDICT_INTERVAL_SEC:
                last_predict_time = now
                raw_probs = model.predict(input_tensor, verbose=0)[0]
                prob_buffer.append(raw_probs)

            if len(prob_buffer) > 0:
                avg_probs = np.mean(prob_buffer, axis=0)
                top_idx = int(np.argmax(avg_probs))
                current_conf = float(avg_probs[top_idx])
                predicted_char = class_names[top_idx]

                if current_conf >= CONFIDENCE_THRESHOLD and (now - last_confirm_time) >= COOLDOWN_SEC:
                    current_label = f"{predicted_char} ({current_conf*100:.1f}%)"

                    if predicted_char == candidate_label:
                        elapsed_hold = now - candidate_start_time
                        progress_ratio = min(1.0, elapsed_hold / HOLD_DURATION_SEC)

                        if elapsed_hold >= HOLD_DURATION_SEC:
                            confirmed_label = predicted_char
                            last_confirm_time = now
                            candidate_label = None
                            candidate_start_time = None
                            prob_buffer.clear()

                            if predicted_char == "space":
                                confirmed_text += " "
                            elif predicted_char == "del":
                                confirmed_text = confirmed_text[:-1]
                            elif predicted_char != "nothing":
                                confirmed_text += predicted_char
                    else:
                        candidate_label = predicted_char
                        candidate_start_time = now
                        progress_ratio = 0.0
                else:
                    candidate_label = None
                    candidate_start_time = None
                    progress_ratio = 0.0
                    if current_conf < CONFIDENCE_THRESHOLD:
                        current_label = f"Ragu: {predicted_char} ({current_conf*100:.1f}%)"

            # Gambar bounding box & bilah progres waktu tahan
            box_color = (0, 200, 0) if progress_ratio >= 1.0 else (0, 165, 255)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)

            if progress_ratio > 0:
                bar_w = int((x2 - x1) * progress_ratio)
                cv2.rectangle(display_frame, (x1, y2 + 6), (x1 + bar_w, y2 + 16), (0, 220, 0), -1)
                cv2.rectangle(display_frame, (x1, y2 + 6), (x2, y2 + 16), (255, 255, 255), 1)
    else:
        prob_buffer.clear()
        candidate_label = None
        candidate_start_time = None
        current_label = "Tangan tidak terdeteksi"
        cnn_view = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

    # Panel Informasi UI
    hand_mode_str = "Tangan Kanan" if USE_RIGHT_HAND else "Tangan Kiri"
    clahe_str = "ON" if USE_CLAHE else "OFF"

    cv2.rectangle(display_frame, (10, 10), (590, 135), (20, 20, 20), -1)
    cv2.putText(display_frame, f"Mode: {hand_mode_str} [H] | CLAHE: {clahe_str} [E]", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
    cv2.putText(display_frame, f"Pembacaan   : {current_label}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display_frame, f"Terkonfirmasi: {confirmed_label} | Teks: {confirmed_text}", (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2)
    cv2.putText(display_frame, f"Min Conf: {int(CONFIDENCE_THRESHOLD*100)}% | Hold: {HOLD_DURATION_SEC}s | [C] Clear [Q] Quit", (20, 122),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

    cv2.imshow("Kamera Utama", display_frame)
    cv2.imshow("Yang Dilihat Model (200x200)", cnn_view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('h'):
        USE_RIGHT_HAND = not USE_RIGHT_HAND
        prob_buffer.clear()
        candidate_label = None
    elif key == ord('e'):
        USE_CLAHE = not USE_CLAHE
        prob_buffer.clear()
    elif key == ord('c'):
        confirmed_text = ""

cap.release()
detector.close()
cv2.destroyAllWindows()