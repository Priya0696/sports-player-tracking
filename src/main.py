from ultralytics import YOLO
import cv2
import os

INPUT_VIDEO_PATH = "input/match.mp4"
OUTPUT_VIDEO_PATH = "output/tracked_match_fixed.mp4"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {INPUT_VIDEO_PATH}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

os.makedirs("output", exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"avc1")
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

if not out.isOpened():
    print("avc1 codec did not work. Trying mp4v codec...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        verbose=False
    )

    annotated_frame = results[0].plot()
    out.write(annotated_frame)

    print(f"Processed frame: {frame_count}")

cap.release()
out.release()

print(f"Done. Output saved to: {OUTPUT_VIDEO_PATH}")
