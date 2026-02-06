from __future__ import annotations

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
N_JOBS: int = -1

# Dataset columns (match your notebook)
ID_COL: str = "Person ID"
TARGET_COL: str = "Sleep Disorder"
BP_COL: str = "Blood Pressure"

# Label mapping (match your notebook)
LABEL_MAP = {
    "None": 0,
    "Insomnia": 1,
    "Sleep Apnea": 2,
}

# Output paths (repo conventions)
DEFAULT_MODEL_PATH = "models/best_model.joblib"
DEFAULT_METADATA_PATH = "models/metadata.json"
DEFAULT_SELECTION_CSV = "outputs/model_selection.csv"
DEFAULT_EVAL_JSON = "outputs/eval_metrics.json"
DEFAULT_CM_PNG = "outputs/confusion_matrix.png"
