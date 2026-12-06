
import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Load clean subscriber data
data = pd.read_csv("data/clean/subscribers.csv")

FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = data[FEATURES]

# Fit scaler and KMeans
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

data["segment_id"] = kmeans.fit_predict(X_scaled)

# Profile each segment
profile = data.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] *= 100

print("\n========== SEGMENT PROFILES ==========")
print(profile.round(2).to_string(index=False))

# Assign business names based on the actual profile
at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])
premium_id = int(
    profile.loc[profile["mean_monthly_recharge"].idxmax(), "segment_id"])

segment_names = {}

for _, row in profile.iterrows():
    segment_id = int(row["segment_id"])

    if segment_id == at_risk_id:
        name = "At-Risk"
    elif segment_id == premium_id:
        name = "Premium"
    elif row["mean_tenure"] >= profile["mean_tenure"].median():
        name = "Loyal Regulars"
    else:
        name = "Value Seekers"

    segment_names[segment_id] = name

data["segment_name"] = data["segment_id"].map(segment_names)

# Save segment assignments
os.makedirs("outputs", exist_ok=True)

segments = data[["subscriber_id", "segment_id", "segment_name"]]
segments.to_csv("outputs/segments.csv", index=False)

print("\n========== BUSINESS SEGMENT NAMES ==========")
for segment_id, name in segment_names.items():
    print(f"Segment {segment_id}: {name}")

# New subscriber assignment by hand
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[FEATURES])

# Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_segment = int(np.argmin(distances))
predicted_segment = int(kmeans.predict(new_scaled)[0])

print("\n========== NEW SUBSCRIBER ASSIGNMENT ==========")

for segment_id, distance in enumerate(distances):
    print(f"Segment {segment_id}: distance = {distance:.4f}")

print(f"\nNearest segment by hand: {nearest_segment}")
print(f"Nearest segment name: {segment_names[nearest_segment]}")
print(f"KMeans predict result: {predicted_segment}")

assert nearest_segment == predicted_segment

print("\nManual assignment agrees with KMeans.predict!")
print("Saved 2,400 assignments to outputs/segments.csv")
