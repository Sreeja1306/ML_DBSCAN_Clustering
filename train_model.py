"""
train_model.py  -  Run once to generate:
  models/dbscan_model.pkl
  models/scaler.pkl
  models/cluster_meta.pkl
  static/knn_distance_chart.png
  static/cluster_chart.png

Dataset: Credit Card Customer Segmentation (Kaggle)
  https://www.kaggle.com/datasets/arjunbhasin2013/ccdata
  Place CSV as: data/credit_card.csv
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ── 1. Load & Clean Data ──────────────────────────────────────────────────────
df = pd.read_csv("data/credit_card.csv")
print("Raw shape:", df.shape)
print("Columns:", df.columns.tolist())

# Drop customer ID column if present
id_cols = [c for c in df.columns if "cust" in c.lower() or "id" in c.lower()]
df.drop(columns=id_cols, inplace=True)

# Fill missing values with median
df.fillna(df.median(numeric_only=True), inplace=True)

print("Cleaned shape:", df.shape)
print("Missing values remaining:", df.isnull().sum().sum())

# ── 2. Feature Selection ──────────────────────────────────────────────────────
# Use key spending/balance features
feature_candidates = [
    "BALANCE", "PURCHASES", "CASH_ADVANCE",
    "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS"
]
features = [f for f in feature_candidates if f in df.columns]
print("Features selected:", features)

X = df[features].values

# ── 3. Scale ──────────────────────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 4. K-NN Distance Plot to Find Optimal Epsilon ────────────────────────────
MIN_SAMPLES = 5
nbrs = NearestNeighbors(n_neighbors=MIN_SAMPLES)
nbrs.fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
knn_distances = np.sort(distances[:, MIN_SAMPLES - 1])[::-1]

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#161b22")

ax.plot(knn_distances, color="#f97316", linewidth=2)
ax.axhline(y=1.5, color="#fde68a", linestyle="--", linewidth=1.5, label="Suggested eps=1.5")
ax.set_title(f"K-NN Distance Plot (k={MIN_SAMPLES}) - Find Optimal Epsilon",
             color="#f97316", fontsize=13, fontweight="bold")
ax.set_xlabel("Points sorted by distance", color="white", fontsize=11)
ax.set_ylabel(f"{MIN_SAMPLES}-NN Distance", color="white", fontsize=11)
ax.tick_params(colors="white")
for spine in ax.spines.values():
    spine.set_edgecolor("#444")
ax.legend(facecolor="#161b22", labelcolor="white")
ax.grid(True, linestyle="--", alpha=0.25)

plt.tight_layout()
plt.savefig("static/knn_distance_chart.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved knn_distance_chart.png")

# ── 5. Grid Search for Best eps & min_samples ─────────────────────────────────
print("\nSearching best eps and min_samples...")
best_sil   = -1
best_eps   = 1.5
best_min   = 5
best_labels = None

results = []
for eps in [0.8, 1.0, 1.2, 1.5, 1.8, 2.0]:
    for min_s in [3, 5, 8, 10]:
        db = DBSCAN(eps=eps, min_samples=min_s)
        lbls = db.fit_predict(X_scaled)
        n_clusters = len(set(lbls)) - (1 if -1 in lbls else 0)
        n_noise    = (lbls == -1).sum()
        if n_clusters < 2 or n_clusters > 15:
            continue
        # Only score non-noise points
        mask = lbls != -1
        if mask.sum() < 10:
            continue
        sil = silhouette_score(X_scaled[mask], lbls[mask])
        results.append({
            "eps": eps, "min_samples": min_s,
            "n_clusters": n_clusters, "n_noise": n_noise,
            "silhouette": round(sil, 4)
        })
        if sil > best_sil:
            best_sil    = sil
            best_eps    = eps
            best_min    = min_s
            best_labels = lbls.copy()
        print(f"  eps={eps:.1f}  min_s={min_s:2d}  "
              f"clusters={n_clusters}  noise={n_noise}  sil={sil:.4f}")

print(f"\nBest: eps={best_eps}  min_samples={best_min}  silhouette={best_sil:.4f}")

results_df = pd.DataFrame(results).sort_values("silhouette", ascending=False)
print(results_df.head(10).to_string(index=False))

# ── 6. Final DBSCAN Model ─────────────────────────────────────────────────────
dbscan = DBSCAN(eps=best_eps, min_samples=best_min)
labels = dbscan.fit_predict(X_scaled)
df["Cluster"] = labels

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise    = (labels == -1).sum()
noise_pct  = round(n_noise / len(labels) * 100, 2)

mask_valid = labels != -1
sil_final  = silhouette_score(X_scaled[mask_valid], labels[mask_valid]) if n_clusters > 1 else 0.0
db_final   = davies_bouldin_score(X_scaled[mask_valid], labels[mask_valid]) if n_clusters > 1 else 0.0

print(f"\nFinal DBSCAN:")
print(f"  Clusters found      : {n_clusters}")
print(f"  Noise points        : {n_noise}  ({noise_pct}%)")
print(f"  Silhouette Score    : {sil_final:.4f}")
print(f"  Davies-Bouldin      : {db_final:.4f}")

# ── 7. PCA for Visualization ──────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df["PCA1"] = X_pca[:, 0]
df["PCA2"] = X_pca[:, 1]

COLORS = [
    "#f97316", "#3b82f6", "#10b981", "#f59e0b",
    "#8b5cf6", "#ec4899", "#14b8a6", "#ef4444",
    "#84cc16", "#06b6d4", "#a855f7", "#f43f5e"
]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor("#0d1117")
for ax in axes:
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

# Left: PCA scatter colored by cluster
noise_mask = labels == -1
axes[0].scatter(X_pca[noise_mask, 0], X_pca[noise_mask, 1],
                c="#6b7280", s=15, alpha=0.4, label="Noise", marker="x")
for k in range(n_clusters):
    mask_k = labels == k
    axes[0].scatter(X_pca[mask_k, 0], X_pca[mask_k, 1],
                    c=COLORS[k % len(COLORS)], label=f"Cluster {k}",
                    alpha=0.75, s=30, edgecolors="none")
axes[0].set_title("DBSCAN Clusters (PCA 2D projection)",
                  color="#f97316", fontsize=13, fontweight="bold")
axes[0].set_xlabel("PCA Component 1", color="white")
axes[0].set_ylabel("PCA Component 2", color="white")
axes[0].legend(facecolor="#161b22", labelcolor="white", fontsize=8,
               loc="upper right", markerscale=1.5)
axes[0].grid(True, linestyle="--", alpha=0.2)

# Right: Balance vs Purchases
axes[1].scatter(df.loc[noise_mask, "BALANCE"], df.loc[noise_mask, "PURCHASES"],
                c="#6b7280", s=15, alpha=0.4, label="Noise", marker="x")
for k in range(n_clusters):
    mask_k = labels == k
    axes[1].scatter(df.loc[mask_k, "BALANCE"], df.loc[mask_k, "PURCHASES"],
                    c=COLORS[k % len(COLORS)], label=f"Cluster {k}",
                    alpha=0.75, s=30, edgecolors="none")
axes[1].set_title("Balance vs Purchases",
                  color="#f97316", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Balance", color="white")
axes[1].set_ylabel("Purchases", color="white")
axes[1].legend(facecolor="#161b22", labelcolor="white", fontsize=8,
               loc="upper right", markerscale=1.5)
axes[1].grid(True, linestyle="--", alpha=0.2)

plt.suptitle(f"DBSCAN Clustering  |  eps={best_eps}  min_samples={best_min}  "
             f"Clusters={n_clusters}  Noise={n_noise}",
             color="white", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("static/cluster_chart.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved cluster_chart.png")

# ── 8. Cluster Stats ──────────────────────────────────────────────────────────
cluster_stats = {}
for k in sorted(set(labels)):
    mask_k = labels == k
    entry = {"count": int(mask_k.sum()), "label": "Noise" if k == -1 else f"Cluster {k}"}
    for feat in features:
        entry[f"avg_{feat.lower()}"] = float(df.loc[mask_k, feat].mean())
    cluster_stats[int(k)] = entry

# ── 9. Save Artifacts ─────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

meta = {
    "best_eps":         best_eps,
    "best_min_samples": best_min,
    "n_clusters":       n_clusters,
    "n_noise":          int(n_noise),
    "noise_pct":        noise_pct,
    "silhouette_score": round(sil_final, 4),
    "db_score":         round(db_final,  4),
    "features":         features,
    "cluster_stats":    cluster_stats,
    "grid_results":     results_df.to_dict(orient="records"),
    "feature_ranges": {
        f + "_min": float(df[f].min()) for f in features
    } | {
        f + "_max": float(df[f].max()) for f in features
    },
    "pca_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
}

pickle.dump(dbscan, open("models/dbscan_model.pkl",  "wb"))
pickle.dump(scaler, open("models/scaler.pkl",         "wb"))
pickle.dump(pca,    open("models/pca.pkl",             "wb"))
pickle.dump(meta,   open("models/cluster_meta.pkl",   "wb"))

print("\nAll artifacts saved!")
print(f"  models/dbscan_model.pkl")
print(f"  models/scaler.pkl")
print(f"  models/pca.pkl")
print(f"  models/cluster_meta.pkl")
