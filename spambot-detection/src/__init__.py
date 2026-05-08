"""
Central configuration for the spambot detection pipeline.

Everything that other modules might want to share — the random seed,
filesystem paths, the canonical feature list, hyperparameter grids —
lives here so we change it in exactly one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
EXTRA_SEEDS = [42, 43, 44, 45, 46]  # for confidence-interval runs

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
ARM_DIR = RESULTS_DIR / "arm"
CLUSTER_DIR = RESULTS_DIR / "cluster"
CLASSIFY_DIR = RESULTS_DIR / "classify"
SPLITS_DIR = RESULTS_DIR / "splits"

for _d in (PROCESSED_DIR, EDA_DIR, ARM_DIR, CLUSTER_DIR, CLASSIFY_DIR, SPLITS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Cresci-2017 subset → class label mapping
# Adjust folder names if your downloaded archive differs.
# ---------------------------------------------------------------------------
SUBSET_TO_CLASS = {
    "genuine_accounts":      "GEN",
    "social_spambots_1":     "SOC",
    "social_spambots_2":     "SOC",
    "social_spambots_3":     "SOC",
    "traditional_spambots_1": "TRD",
    "fake_followers":        "FAK",
}

CLASS_LABELS = ["GEN", "SOC", "TRD", "FAK"]

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
RAW_NUMERIC_FEATURES = [
    "followers_count",
    "friends_count",
    "statuses_count",
    "favourites_count",
    "listed_count",
]

DERIVED_NUMERIC_FEATURES = [
    "account_age_days",
    "follower_friend_ratio",
    "statuses_per_day",
]

BINARY_FEATURES = [
    "verified",
    "has_profile_image",
    "has_description",
    "has_url",
]

# All features fed to models, in canonical order
ALL_FEATURES = RAW_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES + BINARY_FEATURES
NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# Split proportions
# ---------------------------------------------------------------------------
TEST_SIZE = 0.20
VAL_SIZE_OF_REMAINDER = 1 / 8  # 0.10 of total / 0.80 remainder = 0.125

# ---------------------------------------------------------------------------
# Apriori parameters
# ---------------------------------------------------------------------------
APRIORI_MIN_SUPPORT = 0.05
APRIORI_MIN_CONFIDENCE = 0.60
APRIORI_N_BINS = 3  # low / medium / high

# ---------------------------------------------------------------------------
# Hyperparameter grids
# ---------------------------------------------------------------------------
LR_PARAM_GRID = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
}

SVM_PARAM_GRID = {
    "C": [0.1, 1.0, 10.0],
    "gamma": ["scale", 0.01, 0.1, 1.0],
}

RF_PARAM_GRID = {
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 5, 10],
}

CV_FOLDS = 5
SCORING = "f1_macro"
