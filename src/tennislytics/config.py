"""
Centralized paths and directories for Tennislytics.
"""

from pathlib import Path

# config.py is in src/tennislytics/, repo root is two levels up
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
OUTPUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "tennis.db"


def ensure_dirs() -> None:
    for path in (DATA_DIR, RAW_DATA_DIR, OUTPUT_DIR, MODELS_DIR):
        path.mkdir(parents=True, exist_ok=True)
