import cv2
import os

INPUT_VIDEO_PATH = "input/match.mp4"
OUTPUT_FRAME_PATH = "output/sample_frame.jpg"

os.makedirs("output", exist_ok=True)

cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {INPUT_VIDEO_PATH}")

# Choose which frame to extract
# You can change this number later
FRAME_NUMBER = 1500

cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)

ret, frame = cap.read()

if not ret:
    raise ValueError(f"Could not read frame number {FRAME_NUMBER}")

cv2.imwrite(OUTPUT_FRAME_PATH, frame)

cap.release()

print(f"Sample frame saved to: {OUTPUT_FRAME_PATH}")