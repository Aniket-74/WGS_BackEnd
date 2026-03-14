"""
==============================================================================
  WGS Ensemble Service — XGBoost + LightGBM + MLP (97.33% accuracy)
  Project: AI-Powered Gene Mutation Classification Using WGS Data
==============================================================================
  Singleton service that loads pre-trained models and preprocessor,
  then runs weighted soft-voting ensemble inference on WGS genomic features.
==============================================================================
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
_BACKEND_DIR  = Path(__file__).resolve().parent.parent.parent   # backend/
_PROJECT_DIR  = _BACKEND_DIR.parent                              # Final Year Project/
_WGS_OUTPUTS  = _PROJECT_DIR / "Model Traning" / "wgs_model" / "wgs_model_outputs"

XGB_PATH   = str(_WGS_OUTPUTS / "xgb_model.json")
LGB_PATH   = str(_WGS_OUTPUTS / "lgb_model.txt")
MLP_PATH   = str(_WGS_OUTPUTS / "mlp_model.pt")
PREP_PATH  = str(_WGS_OUTPUTS / "wgs_preprocessor.pkl")

# ── Class definitions ─────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Likely Loss-of-Function",
    "Likely Gain-of-Function",
    "Neutral / Passenger",
    "Oncogenic Driver",
    "Tumor Suppressor Inactivation",
    "Drug Resistance",
    "Splicing Altering",
    "CNV Amplification",
    "Structural / Fusion",
]

# Risk mapping per WGS class (0-indexed)
RISK_MAP = {
    0: "High",      # Loss-of-Function
    1: "High",      # Gain-of-Function
    2: "Low",       # Neutral
    3: "High",      # Oncogenic Driver
    4: "High",      # Tumor Suppressor
    5: "High",      # Drug Resistance
    6: "Moderate",  # Splicing
    7: "Moderate",  # CNV Amplification
    8: "High",      # Structural/Fusion
}

CLINICAL_INTERPRETATIONS = {
    "High": (
        "This mutation is classified as clinically significant based on "
        "Whole Genome Sequencing analysis. It is associated with oncogenic "
        "activity, functional protein disruption, or known drug resistance."
    ),
    "Moderate": (
        "This mutation shows moderate genomic impact. It may affect RNA "
        "splicing or gene copy number, warranting clinical evaluation."
    ),
    "Low": (
        "This mutation is classified as a neutral passenger variant with "
        "no predicted functional impact on cancer development."
    ),
}

RECOMMENDATIONS = {
    "High": (
        "Urgent clinical consultation recommended. Consider targeted therapy "
        "evaluation and further sequencing (e.g., RNA-seq, WES). Report to "
        "oncology multidisciplinary team."
    ),
    "Moderate": (
        "Clinical monitoring advised. Perform additional functional assays "
        "to confirm splicing or copy number impact. Follow-up in 3 months."
    ),
    "Low": (
        "No immediate clinical action required. Continue routine genomic "
        "surveillance and annual WGS monitoring."
    ),
}

# Feature order must match training exactly
NUMERIC_FEATURES = [
    "position", "sift_score", "polyphen_score", "cadd_score",
    "gerp_score", "aa_conservation", "tumor_expression_fc",
    "normal_expression", "vaf", "read_depth", "copy_number", "is_hotspot"
]
CATEGORICAL_FEATURES = [
    "gene", "chromosome", "variant_type", "domain_affected", "cancer_type"
]


# ── MLP Architecture (must match training exactly) ────────────────────────────
class WGSMutationNet(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 9, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),  nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256),     nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout * 0.7),
            nn.Linear(256, 128),     nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
#  WGS SERVICE SINGLETON
# ══════════════════════════════════════════════════════════════════════════════

class WGSService:
    _instance    = None
    _xgb_model   = None
    _lgb_model   = None
    _mlp_model   = None
    _preprocessor = None
    _device      = None
    _in_dim      = 17   # 12 numeric + 5 categorical

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_models()
        return cls._instance

    def _load_models(self):
        try:
            logger.info("Loading WGS Ensemble models (XGBoost + LightGBM + MLP)...")

            # ── Preprocessor ───────────────────────────────────────────────────
            if not os.path.exists(PREP_PATH):
                raise FileNotFoundError(f"Preprocessor not found: {PREP_PATH}")
            self._preprocessor = joblib.load(PREP_PATH)
            logger.info(f"  Preprocessor loaded from {PREP_PATH}")

            # ── XGBoost ────────────────────────────────────────────────────────
            import xgboost as xgb
            if not os.path.exists(XGB_PATH):
                raise FileNotFoundError(f"XGBoost model not found: {XGB_PATH}")
            self._xgb_model = xgb.XGBClassifier()
            self._xgb_model.load_model(XGB_PATH)
            logger.info(f"  XGBoost loaded from {XGB_PATH}")

            # ── LightGBM ───────────────────────────────────────────────────────
            import lightgbm as lgb
            if not os.path.exists(LGB_PATH):
                raise FileNotFoundError(f"LightGBM model not found: {LGB_PATH}")
            self._lgb_model = lgb.Booster(model_file=LGB_PATH)
            logger.info(f"  LightGBM loaded from {LGB_PATH}")

            # ── MLP ────────────────────────────────────────────────────────────
            if not os.path.exists(MLP_PATH):
                raise FileNotFoundError(f"MLP model not found: {MLP_PATH}")
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._mlp_model = WGSMutationNet(in_dim=self._in_dim).to(self._device)
            self._mlp_model.load_state_dict(
                torch.load(MLP_PATH, map_location=self._device, weights_only=True)
            )
            self._mlp_model.eval()
            logger.info(f"  MLP loaded from {MLP_PATH} on {self._device}")

            logger.info("WGS Ensemble models ready. Expected accuracy: 97.33%")

        except Exception as e:
            logger.error(f"Failed to load WGS models: {e}")
            self._xgb_model   = None
            self._lgb_model   = None
            self._mlp_model   = None
            self._preprocessor = None

    @property
    def is_loaded(self) -> bool:
        return all([
            self._xgb_model is not None,
            self._lgb_model is not None,
            self._mlp_model is not None,
            self._preprocessor is not None,
        ])

    def _build_dataframe(self, features: Dict[str, Any]) -> pd.DataFrame:
        """Convert incoming feature dict into a properly ordered DataFrame."""
        row = {
            # Numeric features
            "position":            float(features.get("position", 50000000)),
            "sift_score":          float(features.get("sift_score", 0.5)),
            "polyphen_score":      float(features.get("polyphen_score", 0.5)),
            "cadd_score":          float(features.get("cadd_score", 15.0)),
            "gerp_score":          float(features.get("gerp_score", 2.0)),
            "aa_conservation":     float(features.get("aa_conservation", 0.5)),
            "tumor_expression_fc": float(features.get("tumor_expression_fc", 0.0)),
            "normal_expression":   float(features.get("normal_expression", 4.5)),
            "vaf":                 float(features.get("vaf", 0.45)),
            "read_depth":          float(features.get("read_depth", 100)),
            "copy_number":         float(features.get("copy_number", 2)),
            "is_hotspot":          float(features.get("is_hotspot", 0)),
            # Categorical features
            "gene":                str(features.get("gene", "TP53")),
            "chromosome":          str(features.get("chromosome", "17")),
            "variant_type":        str(features.get("variant_type", "SNP")),
            "domain_affected":     str(features.get("domain_affected", "DNA_binding")),
            "cancer_type":         str(features.get("cancer_type", "Lung Adenocarcinoma")),
        }
        return pd.DataFrame([row])

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Run WGS ensemble inference and return structured result."""
        if not self.is_loaded:
            raise RuntimeError(
                "WGS models are not loaded. "
                "Ensure model files exist in Model Traning/wgs_model/wgs_model_outputs/"
            )

        # Build & preprocess
        df = self._build_dataframe(features)
        X  = self._preprocessor.transform(df).astype(np.float32)

        # ── XGBoost probabilities ────────────────────────────────────────────
        p_xgb = self._xgb_model.predict_proba(X)

        # ── LightGBM probabilities ───────────────────────────────────────────
        p_lgb = self._lgb_model.predict(X)   # Booster returns proba directly
        if p_lgb.ndim == 1:
            p_lgb = p_lgb.reshape(1, -1)

        # ── MLP probabilities ────────────────────────────────────────────────
        with torch.no_grad():
            X_t   = torch.FloatTensor(X).to(self._device)
            p_mlp = torch.softmax(
                self._mlp_model(X_t), dim=1
            ).cpu().numpy()

        # ── Weighted ensemble (40% XGB + 35% LGB + 25% MLP) ─────────────────
        avg = 0.40 * p_xgb + 0.35 * p_lgb + 0.25 * p_mlp
        predicted_idx = int(np.argmax(avg, axis=1)[0])
        confidence    = float(avg[0, predicted_idx])

        # Probability dict (class name → probability)
        prob_dict = {
            CLASS_NAMES[i]: round(float(avg[0, i]), 4)
            for i in range(len(CLASS_NAMES))
        }

        predicted_class_1indexed = predicted_idx + 1   # 1-9 for consistency
        risk = RISK_MAP[predicted_idx]

        return {
            "predicted_class":        predicted_class_1indexed,
            "predicted_label":        CLASS_NAMES[predicted_idx],
            "confidence":             round(confidence, 4),
            "probabilities":          prob_dict,
            "risk_level":             risk,
            "clinical_interpretation": CLINICAL_INTERPRETATIONS[risk],
            "recommendation":         RECOMMENDATIONS[risk],
            "model_used":             "WGS-Ensemble (XGBoost+LightGBM+MLP)",
            "model_accuracy":         "97.33%",
            "individual_models": {
                "xgboost":  {"prob": round(float(p_xgb[0, predicted_idx]), 4), "weight": 0.40},
                "lightgbm": {"prob": round(float(p_lgb[0, predicted_idx]), 4), "weight": 0.35},
                "mlp":      {"prob": round(float(p_mlp[0, predicted_idx]), 4), "weight": 0.25},
            }
        }


# Singleton instance
wgs_service = WGSService()
