import pandas as pd
import matplotlib.pyplot as plt
import os

SUMMARY_CSV_PATH = "output/player_summary.csv"
OUTPUT_FOLDER = "output"

if not os.path.exists(SUMMARY_CSV_PATH):
    raise FileNotFoundError("player_summary.csv not found. Run summary.py first.")

df = pd.read_csv(SUMMARY_CSV_PATH)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# -------------------------------
# Chart 1: Top 10 players by distance
# -------------------------------

top_distance = df.sort_values(
    "total_distance_pixels",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

plt.bar(
    top_distance["player_id"].astype(str),
    top_distance["total_distance_pixels"]
)

plt.title("Top 10 Players by Distance Covered")
plt.xlabel("Player ID")
plt.ylabel("Total Distance Covered (pixels)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("output/top_10_distance_players.png", dpi=200)
plt.close()

print("Saved: output/top_10_distance_players.png")


# -------------------------------
# Chart 2: Top 10 fastest players
# -------------------------------

top_speed = df.sort_values(
    "max_speed_pixels_per_second",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

plt.bar(
    top_speed["player_id"].astype(str),
    top_speed["max_speed_pixels_per_second"]
)

plt.title("Top 10 Players by Max Speed")
plt.xlabel("Player ID")
plt.ylabel("Max Speed (pixels/second)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("output/top_10_fastest_players.png", dpi=200)
plt.close()

print("Saved: output/top_10_fastest_players.png")


# -------------------------------
# Chart 3: Team-wise total distance
# -------------------------------

if "team" in df.columns:
    team_distance = (
        df.groupby("team")["total_distance_pixels"]
        .sum()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        team_distance.index,
        team_distance.values
    )

    plt.title("Team-wise Total Distance Covered")
    plt.xlabel("Team")
    plt.ylabel("Total Distance Covered (pixels)")
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig("output/team_distance_comparison.png", dpi=200)
    plt.close()

    print("Saved: output/team_distance_comparison.png")