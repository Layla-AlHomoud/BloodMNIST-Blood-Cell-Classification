### EDA findings (cleaned training split)
- The dataset contains **11,950 training images** across **8 classes**.
- The most frequent class is **neutrophil** (2,330 images); the least frequent is **lymphocyte** (849 images).
- The largest-to-smallest class-count ratio is **2.74:1**, so class-aware metrics are important.
- The class with the highest average brightness is **platelet**; the lowest is **monocyte**. These are descriptive findings, not model accuracy claims.
- Visual inspection and feature summaries indicate why it is useful to compare a flattened-pixel Random Forest with a spatial CNN.
- All plots and tables in this section are derived from training data only.