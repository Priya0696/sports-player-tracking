import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_PATH = "output/player_tracking_data.csv"
OUTPUT_FOLDER = "output"

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError("CSV file not found. Run main.py first.")

df = pd.read_csv(CSV_PATH)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def create_heatmap(data, output_path, title):
    plt.figure(figsize=(10, 6))

    plt.hist2d(
        data["x_position"],
        data["y_position"],
        bins=40
    )

    plt.gca().invert_yaxis()
    plt.colorbar(label="Player position density")

    plt.title(title)
    plt.xlabel("X Position")
    plt.ylabel("Y Position")

    plt.savefig(output_path)
    plt.close()

    print(f"Saved: {output_path}")


# Overall heatmap
create_heatmap(
    df,
    "output/player_heatmap.png",
    "Overall Player Movement Heatmap"
)

# Team-wise heatmaps
if "team" in df.columns:
    teams = df["team"].dropna().unique()

    for team in teams:
        if team == "Unknown" or team == "Other":
            continue
            
        team_data = df[df["team"] == team]

        if len(team_data) == 0:
            continue

        safe_team_name = (
            team.lower()
            .replace(" ", "_")
            .replace("/", "_")
        )

        create_heatmap(
            team_data,
            f"output/{safe_team_name}_heatmap.png",
            f"{team} Movement Heatmap"
        )
else:
    print("No team column found in CSV. Run main.py after adding team detection.")