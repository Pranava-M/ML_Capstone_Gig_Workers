# Gig Analytics — ML Capstone (Team 6)

A machine-learning study of ride-hailing gig work, built as our ML Capstone project and served as an interactive
**Streamlit** dashboard. It uses three 10,000-row ride datasets to answer three questions, one per learning
task:

| Task | Question | Result |
| --- | --- | --- |
| **Regression** | What will a ride's booking value be? | Ten models compared, best model saved and explained |
| **Classification** | Will a booking succeed, or be cancelled by the customer or driver, or find no driver? | Ten models compared against the majority-class baseline, with per-class diagnostics |
| **Clustering** | What kinds of rides are there? | K-Means and agglomerative clustering, k chosen by elbow and silhouette, segments profiled and projected with PCA |

**Live app:** [mlcapstonegigworkers.streamlit.app](https://mlcapstonegigworkers-aerefhkb7voxzvkfxssk7i.streamlit.app/)

## What the app shows

Each task has its own page with three tabs:

- **The data** — the dataset, its distributions and the features used.
- **Model comparison** — every model trained on the same split, with its metrics side by side.
- **Best-model diagnostics** — residuals, confusion matrix or cluster profiles for the winning model.

The classification page reports results honestly: the classes are imbalanced (62% of bookings succeed), so the
models are judged against the majority-class baseline and on macro F1, not on accuracy alone.

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · Plotly · Matplotlib · Seaborn · joblib · Jupyter

## Running it locally

```bash
git clone https://github.com/Pranava-M/ML_Capstone_Gig_Workers.git
cd ML_Capstone_Gig_Workers/Team6_ML_Capstone_Review2
pip install -r requirements.txt
streamlit run app/app.py
```

The trained models are already saved in `models/`, so the app starts without retraining. To retrain, run the
notebooks in `notebooks/`.

## Tests

```bash
cd Team6_ML_Capstone_Review2
pip install -r requirements-dev.txt
python -m pytest -q
```

Each dashboard page is rendered headless with Streamlit's testing tools, which loads every dataset and saved model.
CI runs this on every pull request.

## Repository structure

```text
Team6_ML_Capstone_Review2/
├── app/app.py              Streamlit dashboard
├── data/                   regression, classification and clustering datasets (10k rows each)
├── notebooks/              training and evaluation notebooks, one per task
├── models/                 saved models, metrics and metadata
└── presentation/           Review 2 slides
```

More detail is in the [project README](Team6_ML_Capstone_Review2/README.md).

---

### Author

**Pranav Machireddy** — B.Tech Computer Science and Engineering, Amrita Vishwa Vidyapeetham  
[Portfolio](https://pranav-machireddy.netlify.app) · [LinkedIn](https://www.linkedin.com/in/pranav-machireddy-554163311) · [GitHub](https://github.com/Pranava-M)
