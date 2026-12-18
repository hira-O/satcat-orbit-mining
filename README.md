# SATCAT Orbit Mining

Data Mining course project on the CelesTrak Satellite Catalogue (SATCAT): 69,421 space objects after cleaning.

| Phase | Methods |
|---|---|
| 1. Preprocessing + EDA | cleaning, KNN imputation of RCS, feature engineering |
| 2. Association rules | Apriori vs FP-Growth |
| 3. Clustering | DBSCAN, OPTICS, HDBSCAN, K-Means, eps grid search, t-SNE, UMAP |
| 4. Feature selection + Classification | correlation filter, Mutual Information, Random Forest importance, PCA, 4 classifiers |
| 5. Recommendations | cart recommender from association rules, plus actions backed by the results above |

## Contents
- `notebook/SATCAT_Data_Mining_Final.ipynb`: the full analysis (open in Google Colab, *Run all*).
- `app.py`: the Streamlit dashboard (pages: Catalogue, Association rules, Cart recommender, Orbital shells, t-SNE & UMAP, Recommendations). It only reads the CSV files in `data/`, which the notebook's last section exports.

## Run the dashboard locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
The dashboard is a Streamlit app (a Python server), so it is deployed on **Streamlit Community Cloud**:
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, pick this repository, branch `main`, main file `app.py`.
3. Click **Deploy**.
