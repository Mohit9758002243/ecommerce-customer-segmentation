"""RFM Feature Engineering, K-Means Clustering, PCA 2D Projection, and Joblib Pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEGMENT_LABELS = [
    "High Value Champions",
    "Loyal",
    "At Risk",
    "New",
    "Lost",
]


def generate_synthetic_transactions(n_customers: int = 500, n_txns: int = 4697) -> pd.DataFrame:
    """Generates synthetic transaction data when an external CSV is not provided."""
    rng = np.random.default_rng(42)
    customer_ids = [f"CUST_{i + 1:04d}" for i in range(n_customers)]
    weights = rng.dirichlet(np.ones(n_customers) * 0.8)
    chosen_customers = rng.choice(customer_ids, size=n_txns, p=weights)
    days_ago = rng.integers(1, 365, size=n_txns)
    ref_date = pd.Timestamp("2026-01-01")
    dates = [ref_date - pd.Timedelta(days=int(d)) for d in days_ago]
    amounts = np.round(rng.lognormal(mean=4.1, sigma=0.75, size=n_txns), 2)
    return pd.DataFrame({
        "customer_id": chosen_customers,
        "order_date": dates,
        "amount": amounts,
        "order_id": [f"ORD_{i + 1:05d}" for i in range(n_txns)],
    })


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    ref_date = df["order_date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id", as_index=False).agg(
        Recency=("order_date", lambda s: (ref_date - s.max()).days),
        Frequency=("order_id", "nunique"),
        Monetary=("amount", "sum"),
    )
    return rfm


def main() -> None:
    parser = argparse.ArgumentParser(description="E-Commerce RFM + K-Means segmentation pipeline.")
    parser.add_argument("--data", type=Path, default=None, help="Path to transactions CSV.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"), help="Output directory.")
    args = parser.parse_args()

    if args.data and args.data.exists():
        df = pd.read_csv(args.data, parse_dates=["order_date"])
        print(f"Loaded dataset: {args.data} ({len(df)} transactions)")
    else:
        df = generate_synthetic_transactions()
        print(f"No CSV provided — running with synthetic demo dataset ({len(df)} transactions).")

    rfm = compute_rfm(df)
    features = rfm[["Recency", "Frequency", "Monetary"]]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Evaluate K=2..8 using Elbow (inertia) & Silhouette
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"K={k} | Inertia={km.inertia_:8.2f} | Silhouette={sil:.4f}")

    # Final K=5 Pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=5, n_init=25, random_state=42)),
    ])
    rfm["cluster"] = pipeline.fit_predict(features)

    # Rank clusters by Monetary mean to map readable personas
    order = (
        rfm.groupby("cluster")["Monetary"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    cluster_to_name = {c: SEGMENT_LABELS[i] for i, c in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(cluster_to_name)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out_dir / "rfm_segmentation_pipeline.joblib")
    rfm.to_csv(args.out_dir / "customer_segments.csv", index=False)

    # PCA 2D Visualization
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    rfm["PC1"] = coords[:, 0]
    rfm["PC2"] = coords[:, 1]

    plt.figure(figsize=(8.5, 5.5))
    sns.scatterplot(data=rfm, x="PC1", y="PC2", hue="segment", palette="viridis", s=45, alpha=0.85)
    plt.title("Customer Segments — PCA 2D Projection (K = 5)")
    plt.tight_layout()
    plt.savefig(args.out_dir / "pca_segments.png", dpi=150)
    plt.close()
    print("\nSaved pipeline and PCA visualization to", args.out_dir)


if __name__ == "__main__":
    main()
