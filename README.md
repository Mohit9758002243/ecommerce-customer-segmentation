# E-Commerce Data Analytics — Customer Segmentation

Unsupervised customer segmentation pipeline transforming **4,697 transactions across 500 customers** into 5 actionable behavioral personas using **RFM (Recency, Frequency, Monetary) analysis**, **K-Means clustering**, **Silhouette validation**, and **PCA 2D projection**.

**Author:** Saurabh Shukla ([GitHub](https://github.com/Mohit9758002243) · [LinkedIn](https://www.linkedin.com/in/saurabh-shukla-ab7a81137))

---

## Visual Overview & PCA 2D Clusters

![PCA 2D Customer Segments](assets/pca_clusters.svg)

---

## RFM + K-Means Pipeline Architecture

```mermaid
flowchart LR
    A["4,697 Transactions<br/>(500 Customers)"] --> B["SQL-Style Pandas Aggregation<br/>(Recency, Frequency, Monetary)"]
    B --> C["StandardScaler<br/>(Feature Normalization)"]
    C --> D["Elbow Method & Silhouette<br/>(Optimal K = 5 · Score = 0.4425)"]
    D --> E["PCA 2D Projection & Joblib<br/>(Automated Segmentation)"]
    E --> F["5 Actionable Segments<br/>(CRM & Targeted Campaigns)"]
```

---

## Customer Segments & Business Strategy

| Segment | Behavioral Profile | Recommended Strategy |
| :--- | :--- | :--- |
| **High Value Champions** | Recent, frequent, highest spend | VIP loyalty tiers, early-access perks, referral incentives |
| **Loyal** | Consistent repeat purchasers | Cross-sell bundles and subscription nudges |
| **New** | Recent first-time buyers | Onboarding sequence and second-purchase milestone offers |
| **At Risk** | Previously active, declining recency | Automated win-back triggers and retention offers |
| **Lost** | Long-inactive, low frequency | Low-cost reactivation or ad-spend suppression |

> **Note on Projected Impact:** Targeted segment campaigns vs. blanket campaigns carry an estimated **30–40% projected marketing ROI improvement** (CV projection).

---

## Repository Structure

```text
ecommerce-customer-segmentation/
├── assets/
│   └── pca_clusters.svg
├── notebooks/
│   └── Ecommerce_Customer_Segmentation.ipynb   # RFM, Elbow/Silhouette & PCA plots
├── src/
│   └── segmentation_pipeline.py                # Reproducible Python CLI + Joblib export
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Open Jupyter Notebook
jupyter notebook notebooks/Ecommerce_Customer_Segmentation.ipynb

# Or run via CLI (pass --data path/to/csv, or omit for synthetic demo)
python src/segmentation_pipeline.py
```
