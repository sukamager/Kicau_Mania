import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- KONFIGURASI ---
VIDEO_PATH = "vidio/kucing.mp4"
MODEL_PATH = "models/hand_landmarker.task"
WINDOW_NAME = "Video Player - SUKAMAGER"

# --- SETUP MEDIAPIPE TASK ---
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

detector = vision.HandLandmarker.create_from_options(options)

# --- KAMERA ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# --- VIDEO CONTROL ---
video_cap = None
is_video_playing = False

# --- ANTI SENSITIF (SMOOTHING) ---
open_count = 0
close_count = 0
THRESHOLD = 5  # ubah kalau mau lebih smooth

# --- DETEKSI TANGAN TERBUKA ---
def check_hand_open(landmarks):
    tips = [8, 12, 16, 20]
    count = 0
    for tip in tips:
        if landmarks[tip].y < landmarks[tip - 2].y:
            count += 1
    return count >= 3

print("SUKAMAGER System Active! ✋ = PLAY | ✊ = STOP")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # Convert ke mediapipe format
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = detector.detect(mp_image)

    any_hand_open = False

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            # gambar titik tangan
            for lm in hand_landmarks:
                x = int(lm.x * frame.shape[1])
                y = int(lm.y * frame.shape[0])
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

            if check_hand_open(hand_landmarks):
                any_hand_open = True

    # --- SMOOTH LOGIC ---
    if any_hand_open:
        open_count += 1
        close_count = 0
    else:
        close_count += 1
        open_count = 0

    # --- PLAY VIDEO ---
    if open_count > THRESHOLD:
        if not is_video_playing:
            video_cap = cv2.VideoCapture(VIDEO_PATH)
            is_video_playing = True

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 500, 1100)
            cv2.moveWindow(WINDOW_NAME, 900, 50)

    # --- STOP VIDEO ---
    if close_count > THRESHOLD:
        if is_video_playing:
            cv2.destroyWindow(WINDOW_NAME)
            if video_cap:
                video_cap.release()
            is_video_playing = False

    # --- TAMPILKAN VIDEO ---
    if is_video_playing and video_cap:
        ret_v, v_frame = video_cap.read()
        if ret_v:
            cv2.imshow(WINDOW_NAME, v_frame)
        else:
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # --- TAMPILKAN KAMERA ---
    cv2.imshow("Hand Tracker - SUKAMAGER", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
if video_cap:
    video_cap.release()
cv2.destroyAllWindows()