# E-Commerce Customer Segmentation: Model Training & Evaluation

**Internship Task 2 — SWYNEX Technologies**  
Training, benchmarking, and interpreting unsupervised clustering models on 5,852 preprocessed RFM customer profiles from the **Online Retail II** dataset.

## Modeling Approach
- **Input Features:** Standardized and log-transformed `Recency`, `Frequency`, and `Monetary` features (capped at 1st/99th percentiles to prevent extreme wholesale outliers from distorting centroids).
- **Optimal K Selection:** Tested `K = 2` through `8` using Elbow Inertia, Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index. Chose **K = 4** for the best multi-segment separation (Silhouette `0.3709`, DBI `0.9247`) and clear marketing actionability.
- **Models Compared:** K-Means Clustering, Agglomerative Hierarchical Clustering (Ward Linkage), and Gaussian Mixture Model (GMM).

## Model Evaluation Results (K = 4)
| Model | Silhouette Score (↑) | Davies-Bouldin Index (↓) | Calinski-Harabasz Index (↑) | Cluster Size Range |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means (Winner)** | **0.3709** | **0.9247** | **5,336.86** | **20.7% – 33.6%** |
| Agglomerative (Ward) | 0.2993 | 0.9893 | 4,217.73 | 17.2% – 34.4% |
| Gaussian Mixture (GMM) | 0.2317 | 1.1806 | 3,432.28 | 19.0% – 34.2% |

## Why K-Means Performed Best
1. **Matches Preprocessed Feature Geometry:** Log-transformation, standardization, and outlier capping shaped the RFM space into compact regions suited for Euclidean centroid partitioning.
2. **Global Optimization vs. Greedy Merges:** Agglomerative clustering makes irreversible bottom-up merges, whereas K-Means (`n_init=20`) iteratively reassigns every customer globally to minimize within-cluster variance.
3. **Cleaner Boundaries than GMM:** Retail RFM spending forms a continuous gradient rather than distinct Gaussian clouds, causing GMM's full covariance ellipses to overlap more across segments (DBI `1.1806`).

## Customer Segments & Business Actions (K-Means, K = 4)
| Segment | Customers (%) | Revenue Share | Avg Recency | Avg Orders | Avg Spend (£) | Strategy |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Champions (VIPs)** | 1,210 (20.7%) | **73.8%** | 27.7 days | 18.9 | £10,409 | VIP loyalty rewards & retention |
| **At-Risk Loyalists** | 1,441 (24.6%) | **16.6%** | 227.9 days | 5.1 | £1,970 | Personalized win-back offers |
| **Promising Recent** | 1,237 (21.1%) | **5.9%** | 28.6 days | 3.0 | £816 | Cross-sell & repeat-order bundles |
| **Hibernating** | 1,964 (33.6%) | **3.7%** | 394.2 days | 1.4 | £319 | Low-cost automated re-engagement |

## Visuals
- `01_optimal_k_selection.png` — Elbow curve and Silhouette score across `K = 2..8`
- `02_model_comparison_metrics.png` — Side-by-side comparison across Silhouette, Davies-Bouldin, and Calinski-Harabasz
- `03_pca_model_comparison.png` — 2D PCA cluster projections for all three models
- `04_segment_business_impact.png` — Customer share vs. revenue share and scaled RFM heatmap
