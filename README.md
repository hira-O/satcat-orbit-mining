# OrbitScope · SATCAT Orbit Mining Dashboard

Data Mining course project on the CelesTrak Satellite Catalogue (SATCAT): 69,421 space objects after cleaning.

Pages: Catalogue, Association rules, Orbital shells, t-SNE & UMAP, Recommendations, Cart recommender.
The app only reads the CSV files in `data/`, which the notebook's last section exports.
The full analysis is in `notebook/SATCAT_Data_Mining_Final.ipynb` (open in Google Colab, *Run all*, about 20 minutes).
Section 3.8 tunes DBSCAN with Particle Swarm Optimization (PSO) and compares it with the grid search and our chosen eps 0.05.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, pick this repository, branch `main`, main file `app.py`.
3. Click **Deploy**.
