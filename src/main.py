from ultralytics import YOLO
import cv2
import os
import csv
import math
import numpy as np 
import pandas as pd
from sklearn.cluster import KMeans

def classify_team(frame, box):
    x1, y1, x2, y2 = map(int, box)

    height = y2 - y1
    width = x2 - x1

    if height <= 0 or width <= 0:
        return "Unknown"

    # Crop central body/jersey area
    jersey_x1 = x1 + int(width * 0.20)
    jersey_x2 = x2 - int(width * 0.20)
    jersey_y1 = y1 + int(height * 0.20)
    jersey_y2 = y1 + int(height * 0.70)

    jersey_x1 = max(0, jersey_x1)
    jersey_y1 = max(0, jersey_y1)
    jersey_x2 = min(frame.shape[1], jersey_x2)
    jersey_y2 = min(frame.shape[0], jersey_y2)

    crop = frame[jersey_y1:jersey_y2, jersey_x1:jersey_x2]

    if crop.size == 0:
        return "Unknown"

    pixels = crop.reshape(-1, 3)

    # Remove very dark and very bright pixels
    brightness = pixels.mean(axis=1)
    pixels = pixels[(brightness > 40) & (brightness < 220)]

    if len(pixels) < 10:
        return "Unknown"

    # KMeans finds the main jersey colors automatically
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(pixels)

    colors = kmeans.cluster_centers_
    labels = kmeans.labels_

    # Pick the most common color cluster
    counts = np.bincount(labels)
    dominant_color = colors[np.argmax(counts)]

    blue = dominant_color[0]
    green = dominant_color[1]
    red = dominant_color[2]

    # OpenCV uses BGR, not RGB
    if blue > red and blue > green:
        return "Team Blue"
    elif red > blue and red > green:
        return "Team Red"
    elif green > red and green > blue:
        return "Team Green"
    else:
        return "Team Other"

INPUT_VIDEO_PATH = "input/match.mp4"
OUTPUT_VIDEO_PATH = "output/final_tracking_output.avi"
CSV_OUTPUT_PATH = "output/player_tracking_data.csv"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(INPUT_VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {INPUT_VIDEO_PATH}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

os.makedirs("output", exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

tracking_rows = []
player_previous_positions = {}
player_total_distance = {}
player_trails = {}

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

    annotated_frame = frame.copy()

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            team = classify_team(frame, box)

            center_x = int((x1 + x2) / 2)
            center_y = int(y2)

            current_position = (center_x, center_y)

            if track_id not in player_trails:
                player_trails[track_id] = []

            player_trails[track_id].append(current_position)

            # Keep only recent trail points so the video does not become too messy
            if len(player_trails[track_id]) > 10:
                    player_trails[track_id] = player_trails[track_id][-10:]

            if track_id not in player_total_distance:
                player_total_distance[track_id] = 0

            speed = 0

            if track_id in player_previous_positions:
                previous_position = player_previous_positions[track_id]

                dx = current_position[0] - previous_position[0]
                dy = current_position[1] - previous_position[1]

                distance = math.sqrt(dx ** 2 + dy ** 2)
                player_total_distance[track_id] += distance

                speed = distance * fps

            player_previous_positions[track_id] = current_position

            tracking_rows.append([
                frame_count,
                track_id,
                team,
                center_x,
                center_y,
                round(player_total_distance[track_id], 2),
                round(speed, 2)
            ])

            cv2.rectangle(
                annotated_frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            cv2.circle(
                annotated_frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            trail_points = player_trails.get(track_id, [])

            for i in range(1, len(trail_points)):
                cv2.line(
                    annotated_frame,
                    trail_points[i - 1],
                    trail_points[i],
                    (255, 255, 0),
                    2
                )

            label = f"ID {track_id} | {team} | Speed {round(speed, 1)} px/s"

            cv2.putText(
                annotated_frame,
                label,
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    out.write(annotated_frame)

    print(f"Processed frame: {frame_count}")

cap.release()
out.release()

with open(CSV_OUTPUT_PATH, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "frame",
        "player_id",
        "team",
        "x_position",
        "y_position",
        "total_distance_pixels",
        "speed_pixels_per_second"
    ])
    writer.writerows(tracking_rows)

print(f"Done. Output saved to: {OUTPUT_VIDEO_PATH}")
print(f"Tracking data saved to: {CSV_OUTPUT_PATH}")