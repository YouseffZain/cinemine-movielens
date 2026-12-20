# CineMine: Mining MovieLens 1M to Recommend Movies and Detect Suspicious Raters

**Live app:** https://cinemine-movielens.streamlit.app/

**Course / Project:** Data Mining Project  
**Team Members:**
- Youssef Zein
- Hady Hesham
- Mohammed Sherif
- Mohammed Saber

---

## Overview
CineMine applies all four core data mining techniques to the **MovieLens 1M** dataset (`1,000,209` ratings, `6,040` users, `3,883` movies) and unites them inside an explainable **Hybrid Movie Recommender** and an interactive **Streamlit GUI**:

1. **Outlier Detection:** Standard Deviation (`3σ`), IQR (`1.5×`), Multivariate RMS Z-Score (`2.5`), Mahalanobis Distance (`χ²₀.₉₉`), and Isolation Forest — evaluated on a `60`-bot benchmark (`ROC-AUC = 0.9975`, `F1 = 0.6974` for Isolation Forest) and inspected on real users.
2. **Classification (`liked = rating >= 4`):** Full-dataset (`800k / 200k` stratified split) leakage-free 5-fold out-of-fold feature engineering (smoothed user/movie biases, standard deviations, activity counts, user×genre affinity, and 20-factor residual `TruncatedSVD`). Top model: **HistGradientBoosting** (`Accuracy = 73.95%`, `F1 = 0.7851`, `ROC-AUC = 0.8123`, `PR-AUC = 0.8450`).
3. **Clustering:** K-Means (`k = 5`, `SSE = 86,634.71`, `Silhouette = 0.1076`) vs. Hierarchical Ward (`SSE = 93,691.12`, `Silhouette = 0.0736`, `ARI = 0.3149`), identifying 5 audience taste segments (*Drama/Romance*, *Children's/Animation*, *Action/Sci-Fi*, *Thriller/Crime*, *Comedy/Horror*).
4. **Association Rules (Apriori):** `3,196` frequent itemsets and `5,793` rules (`min_support = 0.10`, `min_confidence = 0.50`) on a `6,032 × 300` liked-movie basket matrix, led by *Reservoir Dogs (1992) -> Pulp Fiction (1994), The Usual Suspects (1995)* (`lift = 3.5905`).
5. **Hybrid Recommender:** Combines Apriori rules, K-Means cluster popularity fallback, and `HistGradientBoosting` `P(like)` re-ranking. On a chronological hold-out (`294` users), it achieves `Precision@10 = 0.0350` and `Hit-Rate@10 = 0.2347` (over **2.1×** `Precision@10` and **+86%** `Hit-Rate@10` vs. the Popularity Baseline).

---

## Dataset & License
Per the **GroupLens MovieLens 1M license**, raw dataset files are **not** bundled inside the submission archive. Download them directly using the included script (or manually from [https://grouplens.org/datasets/movielens/1m/](https://grouplens.org/datasets/movielens/1m/)):

```bash
python download_data.py
```

This downloads `ml-1m.zip` into `data/` and extracts `ratings.dat`, `users.dat`, and `movies.dat` into `data/ml-1m/`.

---

## Setup & Usage

```bash
# 1. Create and activate a Python 3.11 virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download MovieLens 1M
python download_data.py

# 4. Run the full modeling pipeline & regenerate figures/ + outputs/results_summary.json
python run_pipeline.py

# 5. Launch the interactive Streamlit GUI
streamlit run app.py

# 6. (Optional) Regenerate the 4-section PDF report (requires Google Chrome)
python build_report.py
```

To inspect the step-by-step analysis notebook, open `notebook/CineMine.ipynb` in Jupyter / VS Code using the `.venv` kernel.

> `requirements.txt` contains only the runtime dependencies needed by the deployed Streamlit app and pipeline. The full local/notebook freeze (including Jupyter, testing, and macOS-only packages) is kept in `requirements-dev.txt`.

---

## Deploy on Streamlit Community Cloud

The app is live at **https://cinemine-movielens.streamlit.app/** and the public GitHub repository is **[YouseffZain/cinemine-movielens](https://github.com/YouseffZain/cinemine-movielens)**.

To redeploy or deploy a fork:

1. Open the prefilled deployment page:
   `https://share.streamlit.io/deploy?repository=YouseffZain%2Fcinemine-movielens&branch=main&mainModule=app.py`
2. Sign in with GitHub.
3. Confirm **Repository** `YouseffZain/cinemine-movielens`, **Branch** `main`, **Main file path** `app.py`.
4. Optional: open **Advanced settings** and select **Python 3.11** (matches the tested environment), and choose a custom subdomain such as `cinemine`.
5. Click **Deploy**.

On first launch, if `data/ml-1m/` is missing, the app automatically downloads and extracts the MovieLens 1M dataset from GroupLens. No dataset files need to be committed to the repository, in line with the GroupLens license.

---

## Project Structure

```text
Project/
├── app.py                      # Interactive Streamlit GUI (6 pages + CSV upload)
├── download_data.py            # Automated MovieLens 1M downloader
├── run_pipeline.py             # End-to-end modeling & figure generation script
├── build_report.py             # HTML -> PDF 4-section report generator
├── requirements.txt            # Pinned Python dependencies
├── README.md                   # Setup, usage, and license instructions
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Cleaning, imputation, scaling, encoding, baskets
│   ├── outliers.py             # 5 anomaly detectors + 60-bot benchmark
│   ├── classification.py       # OOF stats, 20-SVD, 5 classifiers + Baseline
│   ├── clustering.py           # K-Means, Hierarchical Ward, PCA, scaling test
│   ├── association.py          # Apriori frequent itemsets & rules
│   ├── recommender.py          # Hybrid recommender & temporal hold-out eval
│   └── plots.py                # 17 publication-quality Matplotlib/Seaborn plots
├── notebook/
│   └── CineMine.ipynb          # Complete analytical notebook (Parts 1–5)
├── figures/                    # 17 analysis figures + 3 Streamlit GUI screenshots
├── outputs/
│   └── results_summary.json    # Verified numeric metrics & audit summary
└── report/
    └── CineMine_Report.pdf     # Final 4-section submission report
```
