# Social Spambot Detection on Twitter

Multi-class behavioral profiling of Twitter accounts on the Cresci-2017 dataset.
Classes: **GEN** (genuine), **SOC** (social spambot), **TRD** (traditional spambot), **FAK** (fake follower).

CNG514 — Data Mining, Spring 2026
Middle East Technical University, Northern Cyprus Campus
Authors: Arisha Ahmad, Sonum Shahid

## Pipeline overview

1. **EDA** — distribution checks across the four classes
2. **Preprocessing** — feature engineering, imputation, stratified split, scaling, discretization
3. **Association rule mining** — Apriori over discretized features
4. **Clustering** — k-means (k=4), NMI / Purity / ARI
5. **Classification** — Logistic Regression, SVM, Random Forest + baselines
6. **Evaluation** — 5-seed CIs, per-class metrics, confusion matrices

No NLP. No GPU. Runs in under 15 minutes on an Apple M1 MacBook Air.

All six pipeline phases are fully implemented. A single command (`python -m src.run_pipeline`) runs the whole thing end-to-end and produces every figure, table, and metric the report references under `results/`.

## Outputs at a glance

| Phase | Headline outputs |
| ----- | ---------------- |
| 1 EDA | class counts, missingness summary printed to stdout |
| 2 Preprocessing | `data/processed/*.parquet`, `results/scaler.pkl`, `results/discretizer.pkl`, `results/splits/seed_42.json` |
| 3 ARM  | `results/arm/rules_all.csv`, `rules_top10_per_class.csv`, `summary.txt` |
| 4 Clustering | `results/cluster/{pca_projection,cluster_class_heatmap,elbow_silhouette}.png`, `metrics.csv`, `summary.txt` |
| 5 Classification | per-model `confusion_*.png`, `importance_*.png`, `model_*.pkl`, `summary_macro_f1.csv`, `per_class_metrics.csv`, `best_hyperparameters.csv` |
| 6 Multi-seed | `metrics_long.csv`, `metrics_aggregated.csv`, `headline_macro_f1.csv`, `summary_multi_seed.txt` |

## Getting started

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd spambot-detection

# 2. Create environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Download Cresci-2017 from
#    https://botometer.osome.iu.edu/bot-repository/datasets.html
#    Place the four users.csv files under data/raw/ following the layout below.

# 4. Run the pipeline
python -m src.run_pipeline                    # full pipeline (~5–10 min)
python -m src.run_pipeline --skip-multiseed   # skip the slow phase 6
python -m src.run_pipeline --phase 3          # run a single phase
```

### Want to test the pipeline without the real data?

```bash
python scripts/make_synthetic_data.py    # writes Cresci-shaped CSVs to data/raw
python -m src.run_pipeline               # runs end-to-end on the synthetic data
```

## Expected data layout

```
data/raw/
├── genuine_accounts/users.csv
├── social_spambots_1/users.csv
├── social_spambots_2/users.csv
├── social_spambots_3/users.csv
├── traditional_spambots_1/users.csv
└── fake_followers/users.csv
```

The three `social_spambots_*` folders are concatenated into a single `SOC` class.
We **only** use `users.csv` from each subset; `tweets.csv` is ignored entirely.

## Repository layout

```
spambot-detection/
├── data/
│   ├── raw/            # original CSVs (gitignored)
│   └── processed/      # cleaned/merged parquet (gitignored)
├── notebooks/          # exploratory only — no production code
├── scripts/
│   └── make_synthetic_data.py   # optional dummy-data generator for testing
├── src/
│   ├── __init__.py     # global config (RANDOM_SEED, paths)
│   ├── preprocess.py   # loading, merging, imputation, splitting
│   ├── features.py     # derived features, scaling, discretization
│   ├── arm.py          # Apriori association rule mining
│   ├── cluster.py      # k-means + NMI / Purity / ARI
│   ├── classify.py     # LR, SVM, RF + baselines + tuning + multi-seed
│   ├── evaluate.py     # metrics, confusion matrices, CIs
│   └── run_pipeline.py # end-to-end entry point
├── results/            # metrics, figures, rule lists (gitignored except .gitkeep)
├── report/             # LaTeX final report
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducibility

Every script reads `RANDOM_SEED = 42` from `src/__init__.py`. Splits are persisted to
`results/splits/seed_42.json`. The fitted scaler and discretizer are saved with `joblib`
so downstream phases use the exact same transforms.

## Hypotheses

| ID  | Statement                                                                    |
| --- | ---------------------------------------------------------------------------- |
| H1  | Best classifier macro-F1 ≥ 0.75 on the test set                              |
| H2  | Random Forest > SVM and Logistic Regression on macro-F1                      |
| H3  | k-means (k=4) NMI ≥ 0.35 against ground-truth labels                         |
| H4  | ≥5 Apriori rules per class with confidence ≥ 0.70                            |

## License

Coursework — not licensed for redistribution.
