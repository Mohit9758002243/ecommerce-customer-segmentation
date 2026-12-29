# E-Commerce Data Analytics — Customer Segmentation

Unsupervised customer segmentation pipeline transforming **4,697 transactions across 500 customers** into actionable behavioral personas using **RFM (Recency, Frequency, Monetary) analysis**, **K-Means clustering**, **Silhouette validation**, and **PCA 2D projection**.

**Author:** Saurabh Shukla ([GitHub](https://github.com/Mohit9758002243))

---

## Methodology & Verified Results

- **Dataset Scope**: 4,697 transactional records from 500 e-commerce customers
- **Feature Engineering**: SQL-style Pandas aggregations computing Recency, Frequency, and Monetary value per customer
- **Clustering & Validation**:
  - Elbow Method (inertia minimization) & Silhouette Analysis
  - Optimal **K = 5** with **Silhouette Score = 0.4425**
- **Customer Segments Identified**:
  1. High Value Champions
  2. Loyal
  3. At Risk
  4. New
  5. Lost
- **Visualization & Deployment**: PCA 2D scatter projection, RFM cluster profiling, and automated `Joblib` segmentation pipeline
- **Projected Impact**: Estimated **30–40% marketing ROI improvement** (CV projection for targeted vs blanket campaigns)

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run with your transactions CSV or omit --data to run the synthetic demo
python src/segmentation_pipeline.py
```
