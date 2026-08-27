import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_PATH = "output/player_tracking_data.csv"
OUTPUT_PATH = "output/topdown_player_map_clean.png"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("Tracking CSV not found. Run main.py first.")

df = pd.read_csv(CSV_PATH)

# Count how long each player was tracked
player_counts = df["player_id"].value_counts()

# Keep only stable players tracked for at least 100 frames
stable_player_ids = player_counts[player_counts >= 100].index

df = df[df["player_id"].isin(stable_player_ids)]

# Keep only top 10 most tracked players
top_players = df["player_id"].value_counts().head(10).index
df = df[df["player_id"].isin(top_players)]

# Sample every 5th frame to reduce messy lines
df = df[df["frame"] % 5 == 0]

plt.figure(figsize=(12, 7))

plt.xlim(0, df["x_position"].max())
plt.ylim(0, df["y_position"].max())
plt.gca().invert_yaxis()

for player_id in df["player_id"].unique():
    player_data = df[df["player_id"] == player_id].sort_values("frame")

    plt.plot(
        player_data["x_position"],
        player_data["y_position"],
        linewidth=1.2,
        alpha=0.7,
        label=f"Player {player_id}"
    )

plt.title("Clean Top-Down Player Movement Map")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.legend(loc="upper right", fontsize=8)

plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
plt.close()

print(f"Clean top-down map saved to: {OUTPUT_PATH}")