"""
==============================================================================
  Configuration — Pydantic Settings
==============================================================================
  Centralised configuration for the FastAPI backend. All file paths,
  model constants, and API settings are defined here so that every
  module imports from a single source of truth.
==============================================================================
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache


# ── Resolve project root (two levels up from backend/app/) ────────────────

_BACKEND_DIR = Path(__file__).resolve().parent.parent          # backend/
_PROJECT_DIR = _BACKEND_DIR.parent                              # Final Year Project/

# ── Default paths to trained artefacts ────────────────────────────────────

_BIOBERT_OUTPUTS = _PROJECT_DIR / "Model Traning" / "biobert" / "biobert_outputs_v3"
_BASELINE_MODELS = _PROJECT_DIR / "Model Traning" / "Models"
_PROCESSED_DATA  = _PROJECT_DIR / "dataset" / "processed data"
_WGS_OUTPUTS     = _PROJECT_DIR / "Model Traning" / "wgs_model" / "wgs_model_outputs"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables with sensible
    defaults pointing at the standard project layout.

    Any setting can be overridden via an env-var with the same name
    (case-insensitive) or via a `.env` file in the backend/ directory.
    """
    # ── Paths ────────────────────────────────────────────────────────
    BASE_DIR: str = str(_BACKEND_DIR)

    # ── API ───────────────────────────────────────────────────────────
    APP_TITLE: str = "Gene Mutation Classification API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Production-ready REST API for AI-powered gene mutation "
        "classification using BioBERT and Logistic Regression."
    )
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False
    CORS_ORIGINS: list[str] = ["*"]

    # ── Authentication ───────────────────────────────────────────────
    API_KEYS: list[str] = []  # Set via env: API_KEYS='["key1","key2"]'

    # ── BioBERT model artefacts ───────────────────────────────────────
    BIOBERT_MODEL_NAME: str = "dmis-lab/biobert-base-cased-v1.1"
    BIOBERT_MODEL_PATH: str = str(_BIOBERT_OUTPUTS / "best_model.pt")
    BIOBERT_TOKENIZER_PATH: str = str(_BIOBERT_OUTPUTS / "tokenizer")
    BIOBERT_LABEL_ENCODER_PATH: str = str(_BIOBERT_OUTPUTS / "label_encoder.pkl")
    BIOBERT_METRICS_PATH: str = str(_BIOBERT_OUTPUTS / "metrics.json")

    # ── BioBERT model constants ───────────────────────────────────────
    NUM_CLASSES: int = 9
    MAX_LEN: int = 512
    HEAD_TOKENS: int = 255
    TAIL_TOKENS: int = 255
    DROPOUT_RATE: float = 0.3
    HIDDEN_SIZE: int = 768

    # ── Baseline model artefacts ──────────────────────────────────────
    BASELINE_MODEL_PATH: str = str(_BASELINE_MODELS / "baseline_logreg.pkl")
    BASELINE_METRICS_PATH: str = str(_BASELINE_MODELS / "baseline_metrics.json")
    TFIDF_PATH: str = str(_PROCESSED_DATA / "tfidf.pkl")
    BASELINE_LABEL_ENCODER_PATH: str = str(_PROCESSED_DATA / "label_encoder.pkl")

    # ── WGS Ensemble model artefacts (PRIMARY MODEL — 97.33%) ─────────
    WGS_XGB_PATH:        str = str(_WGS_OUTPUTS / "xgb_model.json")
    WGS_LGB_PATH:        str = str(_WGS_OUTPUTS / "lgb_model.txt")
    WGS_MLP_PATH:        str = str(_WGS_OUTPUTS / "mlp_model.pt")
    WGS_PREPROCESSOR:   str = str(_WGS_OUTPUTS / "wgs_preprocessor.pkl")
    WGS_METRICS_PATH:    str = str(_WGS_OUTPUTS / "metrics_test.json")
    WGS_CONFUSION_MATRIX: str = str(_WGS_OUTPUTS / "confusion_matrix_test.png")
    WGS_FEATURE_IMPORTANCE: str = str(_WGS_OUTPUTS / "feature_importance.png")
    WGS_REPORT_PATH:     str = str(_WGS_OUTPUTS / "report_test.txt")

    class Config:
        env_file = str(_BACKEND_DIR / ".env")
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton of the application settings."""
    return Settings()


# Singleton instance for consistent imports
settings = get_settings()
