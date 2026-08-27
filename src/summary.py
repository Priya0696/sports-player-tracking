import pandas as pd
import os

CSV_PATH = "output/player_tracking_data.csv"
SUMMARY_OUTPUT_PATH = "output/player_summary.csv"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("Tracking CSV not found. Run main.py first.")

df = pd.read_csv(CSV_PATH)

summary = (
    df.groupby("player_id")
    .agg(
        team=("team", lambda x: x.mode()[0] if not x.mode().empty else "Unknown"),
        total_distance_pixels=("total_distance_pixels", "max"),
        average_speed_pixels_per_second=("speed_pixels_per_second", "mean"),
        max_speed_pixels_per_second=("speed_pixels_per_second", "max"),
        frames_tracked=("frame", "count"),
    )
    .reset_index()
)

summary["total_distance_pixels"] = summary["total_distance_pixels"].round(2)
summary["average_speed_pixels_per_second"] = summary["average_speed_pixels_per_second"].round(2)
summary["max_speed_pixels_per_second"] = summary["max_speed_pixels_per_second"].round(2)

summary.to_csv(SUMMARY_OUTPUT_PATH, index=False)

print(f"Player summary saved to: {SUMMARY_OUTPUT_PATH}")
print(summary)