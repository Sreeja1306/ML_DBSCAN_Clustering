import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DBSCAN Clustering",
    page_icon=None,
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Load Artifacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    scaler = pickle.load(open("models/scaler.pkl",        "rb"))
    pca    = pickle.load(open("models/pca.pkl",            "rb"))
    meta   = pickle.load(open("models/cluster_meta.pkl",  "rb"))
    return scaler, pca, meta

scaler, pca, meta = load_artifacts()

# ── Title ─────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 class='main-title'>DBSCAN Credit Card Segmentation</h1>",
    unsafe_allow_html=True
)
st.markdown(
    """
    <div class='info-box'>
    Detect customer clusters and outliers using
    <b>DBSCAN (Density-Based Spatial Clustering)</b>
    &nbsp;|&nbsp; Dataset: Credit Card Customer Segmentation
    </div>
    """,
    unsafe_allow_html=True
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("Algorithm Info")
st.sidebar.success("Algorithm: DBSCAN")
st.sidebar.info(f"Best eps: {meta['best_eps']}")
st.sidebar.info(f"Best min_samples: {meta['best_min_samples']}")
st.sidebar.info("Features:")
for f in meta["features"]:
    st.sidebar.write(f"- {f.replace('_', ' ').title()}")
st.sidebar.success("Dataset: Credit Card Segmentation")
st.sidebar.markdown("---")
st.sidebar.subheader("Model Metrics")
st.sidebar.metric("Clusters Found",    meta["n_clusters"])
st.sidebar.metric("Noise Points",      f"{meta['n_noise']}  ({meta['noise_pct']}%)")
st.sidebar.metric("Silhouette Score",  f"{meta['silhouette_score']:.4f}")
st.sidebar.metric("Davies-Bouldin",    f"{meta['db_score']:.4f}")
st.sidebar.metric("PCA Var Explained", f"{sum(meta['pca_variance'])*100:.1f}%")

# ── Top Metric Cards ──────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Clustering Summary")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clusters Found",    meta["n_clusters"])
c2.metric("Noise Points",      meta["n_noise"])
c3.metric("Noise Percentage",  f"{meta['noise_pct']}%")
c4.metric("Silhouette Score",  f"{meta['silhouette_score']:.4f}")

# ── Charts ────────────────────────────────────────────────────────────────────
st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("K-NN Distance Plot (Epsilon Selection)")
    if os.path.exists("static/knn_distance_chart.png"):
        st.image("static/knn_distance_chart.png", use_column_width=True)
        st.caption(
            "The 'elbow' in the K-NN distance curve indicates the optimal epsilon. "
            "Points to the left of the elbow are core points; to the right are noise."
        )
    else:
        st.warning("Run train_model.py first.")

with col_right:
    st.subheader("DBSCAN Cluster Map")
    if os.path.exists("static/cluster_chart.png"):
        st.image("static/cluster_chart.png", use_column_width=True)
        st.caption(
            "Grey crosses are noise points (outliers). "
            "Each color represents a dense cluster automatically found by DBSCAN."
        )
    else:
        st.warning("Run train_model.py first.")

# ── Grid Search Results Table ─────────────────────────────────────────────────
st.markdown("---")
st.subheader("Hyperparameter Grid Search Results")
st.caption("Top configurations ranked by Silhouette Score (noise points excluded from scoring).")

if meta.get("grid_results"):
    grid_df = pd.DataFrame(meta["grid_results"]).sort_values("silhouette", ascending=False)
    st.dataframe(grid_df.head(10), use_container_width=True)

# ── Cluster Profile Table ─────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Cluster Characteristics")

rows = []
for k, stats in meta["cluster_stats"].items():
    row = {
        "Cluster":  "Noise (-1)" if k == -1 else f"Cluster {k}",
        "Customers": stats["count"],
    }
    for feat in meta["features"]:
        key = f"avg_{feat.lower()}"
        if key in stats:
            row[f"Avg {feat.replace('_',' ').title()}"] = f"{stats[key]:,.1f}"
    rows.append(row)

st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ── What Makes DBSCAN Unique ──────────────────────────────────────────────────
st.markdown("---")
st.subheader("How DBSCAN Works")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Core Points**")
    st.write(
        f"A point is a core point if at least "
        f"{meta['best_min_samples']} points fall within "
        f"epsilon={meta['best_eps']} radius of it."
    )
with col2:
    st.markdown("**Border Points**")
    st.write(
        "A point reachable from a core point but not itself a core point. "
        "Assigned to the cluster of its nearest core point."
    )
with col3:
    st.markdown("**Noise Points**")
    st.write(
        f"Points not reachable from any core point. "
        f"Labeled as -1. This dataset has {meta['n_noise']} noise points "
        f"({meta['noise_pct']}% of all customers)."
    )

# ── Prediction Section ────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("Predict: Core Cluster or Noise?")
st.write(
    "DBSCAN does not directly predict new points. "
    "We assign new points to the nearest cluster centroid "
    "or label them as noise if they fall outside the density threshold."
)

fr = meta["feature_ranges"]
feat_inputs = {}
cols = st.columns(3)

for i, feat in enumerate(meta["features"]):
    fmin = fr.get(f"{feat}_min", 0)
    fmax = fr.get(f"{feat}_max", 10000)
    fmid = (fmin + fmax) / 2
    with cols[i % 3]:
        feat_inputs[feat] = st.number_input(
            feat.replace("_", " ").title(),
            min_value=float(fmin),
            max_value=float(fmax),
            value=float(round(fmid, 2)),
            step=float(round((fmax - fmin) / 100, 2))
        )

if st.button("Predict Cluster"):
    X_input  = np.array([[feat_inputs[f] for f in meta["features"]]])
    X_scaled_input = scaler.transform(X_input)

    # Compute cluster centroids from stored stats (exclude noise)
    valid_clusters = [k for k in meta["cluster_stats"] if k != -1]
    centroids = np.array([
        [meta["cluster_stats"][k].get(f"avg_{f.lower()}", 0) for f in meta["features"]]
        for k in valid_clusters
    ])
    centroids_scaled = scaler.transform(centroids)
    dists   = np.linalg.norm(X_scaled_input - centroids_scaled, axis=1)
    nearest = int(np.argmin(dists))
    min_dist = float(np.min(dists))
    cluster  = valid_clusters[nearest]

    # If distance is large, likely noise
    NOISE_THRESHOLD = meta["best_eps"] * 2.5
    is_noise = min_dist > NOISE_THRESHOLD

    if is_noise:
        st.markdown(
            """
            <div class='noise-box'>
                This customer appears to be an <b>Outlier / Noise Point</b><br>
                <span style='font-size:18px; color:#d1d5db;'>
                Does not densely fit any existing cluster.
                May represent unusual spending behaviour.
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        stats = meta["cluster_stats"][cluster]
        st.markdown(
            f"""
            <div class='result-box'>
                This customer belongs to<br>
                <span>Cluster {cluster}</span><br>
                <small style='font-size:18px; color:#e0e0e0;'>
                Distance to centroid: {min_dist:.3f}
                </small>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown("---")
        st.markdown("### Cluster Profile")
        stat_cols = st.columns(len(meta["features"]))
        for col_w, feat in zip(stat_cols, meta["features"]):
            key = f"avg_{feat.lower()}"
            if key in stats:
                col_w.metric(f"Avg {feat.replace('_',' ').title()}", f"{stats[key]:,.1f}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888;'>"
    "Unsupervised ML - Module 1 - DBSCAN Clustering - Credit Card Dataset"
    "</p>",
    unsafe_allow_html=True
)
