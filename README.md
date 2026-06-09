# DBSCAN Clustering - Credit Card Customer Segmentation
Unsupervised ML - Module 1 - Assignment 3

---

## Dataset
**Credit Card Customer Segmentation** - Download from Kaggle:
  https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

Place the downloaded file as:
  DBSCAN_Clustering_Tek/data/credit_card.csv

---

## Project Structure

  DBSCAN_Clustering_Tek/
  ├── app.py                           <- Streamlit web app
  ├── train_model.py                   <- Train and save model artifacts
  ├── requirements.txt
  ├── README.md
  ├── data/
  │   └── credit_card.csv              <- (download from Kaggle)
  ├── models/
  │   ├── dbscan_model.pkl             <- Trained DBSCAN model (generated)
  │   ├── scaler.pkl                   <- StandardScaler (generated)
  │   ├── pca.pkl                      <- PCA transformer (generated)
  │   └── cluster_meta.pkl            <- Cluster stats and metadata (generated)
  ├── notebooks/
  │   └── DBSCAN_Clustering.ipynb     <- Full hands-on notebook
  └── static/
      ├── styles.css
      ├── knn_distance_chart.png       <- (generated)
      └── cluster_chart.png           <- (generated)

---

## Quick Start

  pip install -r requirements.txt
  python train_model.py
  streamlit run app.py

---

## Algorithm: DBSCAN

  Epsilon (eps)    : Auto-selected via K-NN Distance Plot + grid search
  min_samples      : Auto-selected via grid search
  Metric           : Euclidean
  Features         : BALANCE, PURCHASES, CASH_ADVANCE, CREDIT_LIMIT, PAYMENTS, MINIMUM_PAYMENTS

---

## What Makes DBSCAN Different

  Point Type    Description
  Core          Has at least min_samples neighbours within eps radius
  Border        Reachable from a core point; not dense enough to be core
  Noise         Not reachable from any core point; treated as outlier (-1)

  Unlike K-Means and Hierarchical Clustering:
  - K does not need to be specified upfront
  - Finds clusters of arbitrary shape
  - Explicitly labels outliers as noise
  - Deterministic (no random initialization)

---

## Evaluation Metrics

  Silhouette Score     - Computed on non-noise points only (higher is better)
  Davies-Bouldin Index - Computed on non-noise points only (lower is better)
  Noise Percentage     - Proportion of points labelled as outliers

---

## Hyperparameter Selection Strategy

  1. Plot K-NN distance curve (k = min_samples)
  2. Identify the elbow point -> suggests optimal eps
  3. Run grid search over eps x min_samples combinations
  4. Select config with highest silhouette score and meaningful cluster count
