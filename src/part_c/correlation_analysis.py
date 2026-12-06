
import pandas as pd

data = pd.read_csv("data/clean/subscribers.csv")

FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = data[FEATURES].corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3).to_string())

print("\n========== PAIRS WITH ABSOLUTE CORRELATION ABOVE 0.9 ==========")

for i in range(len(FEATURES)):
    for j in range(i + 1, len(FEATURES)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{FEATURES[i]} <-> {FEATURES[j]}: "
                f"{correlation:.3f}"
            )
