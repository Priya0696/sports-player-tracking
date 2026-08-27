# Sports Player Tracking and Analytics System

A computer vision project that analyzes sports broadcast videos by detecting, tracking, and analyzing player movement using YOLOv8, ByteTrack, OpenCV, and Python.

## Project Overview

This project takes a sports match video as input and processes it frame by frame. It detects players, assigns unique tracking IDs, classifies teams using jersey color, calculates movement metrics, generates heatmaps, and creates analytics charts.

The goal of this project is to demonstrate a complete sports analytics pipeline using computer vision and multi-object tracking.

## Features

- Player detection using YOLOv8
- Multi-object tracking using ByteTrack
- Unique player ID assignment
- Player movement trails on video
- Team detection using jersey color and KMeans clustering
- Player position tracking frame by frame
- Distance covered calculation
- Speed estimation
- Player-wise summary report
- Overall player movement heatmap
- Team-wise movement heatmaps
- Analytics charts for distance and speed

## Tech Stack

- Python
- YOLOv8
- ByteTrack
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Project Pipeline

```text
Input Sports Video
        ↓
YOLOv8 Player Detection
        ↓
ByteTrack Multi-Object Tracking
        ↓
Team Classification using Jersey Color
        ↓
Player Position Tracking
        ↓
Speed and Distance Calculation
        ↓
Heatmaps and Analytics Charts
        ↓
Final Annotated Output Video


Project Structure

sports-player-tracking/
├── assets/
│   ├── player_heatmap.png
│   ├── top_10_distance_players.png
│   ├── top_10_fastest_players.png
│   └── team_distance_comparison.png
├── input/
│   └── match.mp4
├── output/
│   ├── final_tracking_output.avi
│   ├── player_tracking_data.csv
│   ├── player_summary.csv
│   └── generated visual outputs
├── src/
│   ├── main.py
│   ├── heatmap.py
│   ├── summary.py
│   ├── analytics_charts.py
│   ├── topdown_map.py
│   └── extract_frame.py
├── requirements.txt
├── .gitignore
└── README.md