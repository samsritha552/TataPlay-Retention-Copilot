
import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load all 2,400 clean subscribers
data = pd.read_csv("data/clean/subscribers.csv")

# Features used for clustering
CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = data[CLUSTER_FEATURES]

# Standardise the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compare K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })

# Display results
results_df = pd.DataFrame(results)

print("\n========== K-MEANS COMPARISON ==========")
print(results_df.to_string(index=False))

# Save the comparison table
os.makedirs("outputs", exist_ok=True)
results_df.to_csv("outputs/kmeans_metrics.csv", index=False)

print("\nResults saved to outputs/kmeans_metrics.csv")
