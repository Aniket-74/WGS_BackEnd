"""
==============================================================================
  SQLAlchemy ORM Models — WGS Mutation Classification Platform
==============================================================================
  Tables:
    - wgs_predictions  : Full WGS Ensemble prediction records (primary)
    - predictions      : Legacy text-based prediction records (Baseline)
    - users            : Registered user accounts
    - audit_log        : Tracks all system actions for traceability
==============================================================================
"""

from sqlalchemy import (
    Column, Integer, String, Float, DateTime,
    JSON, Boolean, Text, ForeignKey, Enum
)
from sqlalchemy.orm import relationship
from app.db.database import Base
from datetime import datetime
import enum


# ── Enums ─────────────────────────────────────────────────────────────────────

class RiskLevel(str, enum.Enum):
    HIGH     = "High"
    MODERATE = "Moderate"
    LOW      = "Low"

class ModelType(str, enum.Enum):
    WGS_ENSEMBLE = "WGS-Ensemble (XGBoost+LightGBM+MLP)"
    BASELINE     = "Baseline (LogReg)"
    BIOBERT      = "BioBERT"


# ══════════════════════════════════════════════════════════════════════════════
#  WGS PREDICTION (PRIMARY — 97.33% model)
# ══════════════════════════════════════════════════════════════════════════════

class WGSPrediction(Base):
    """
    Stores every prediction made by the WGS Ensemble model.
    All 17 input genomic features are persisted alongside the result
    for full reproducibility and audit traceability.
    """
    __tablename__ = "wgs_predictions"

    id = Column(Integer, primary_key=True, index=True)

    # ── Categorical genomic inputs ────────────────────────────────────────────
    gene             = Column(String(50),  nullable=False, index=True)
    chromosome       = Column(String(5),   nullable=False)
    variant_type     = Column(String(30),  nullable=False)
    domain_affected  = Column(String(60),  nullable=True)
    cancer_type      = Column(String(60),  nullable=True, index=True)
    clinical_text    = Column(Text,        nullable=True)

    # ── Numeric genomic inputs ────────────────────────────────────────────────
    position             = Column(Integer, nullable=True)
    sift_score           = Column(Float,   nullable=True)
    polyphen_score       = Column(Float,   nullable=True)
    cadd_score           = Column(Float,   nullable=True)
    gerp_score           = Column(Float,   nullable=True)
    aa_conservation      = Column(Float,   nullable=True)
    tumor_expression_fc  = Column(Float,   nullable=True)
    normal_expression    = Column(Float,   nullable=True)
    vaf                  = Column(Float,   nullable=True)
    read_depth           = Column(Integer, nullable=True)
    copy_number          = Column(Float,   nullable=True)
    is_hotspot           = Column(Integer, nullable=True)

    # ── Prediction outputs ────────────────────────────────────────────────────
    predicted_class          = Column(Integer,       nullable=False)
    predicted_label          = Column(String(80),    nullable=False)
    confidence               = Column(Float,         nullable=False)
    risk_level               = Column(String(20),    nullable=False, index=True)
    clinical_interpretation  = Column(Text,          nullable=True)
    recommendation           = Column(Text,          nullable=True)
    model_used               = Column(String(60),    nullable=False, default="WGS-Ensemble")
    model_accuracy           = Column(String(10),    nullable=False, default="97.33%")

    # ── Probability distributions ─────────────────────────────────────────────
    probabilities      = Column(JSON, nullable=True)   # {class_name: prob}
    individual_models  = Column(JSON, nullable=True)   # {xgboost: {prob, weight}, ...}

    # ── User linkage (optional) ──────────────────────────────────────────────
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    user    = relationship("User", back_populates="wgs_predictions")

    # ── Metadata ──────────────────────────────────────────────────────────────
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    session_id = Column(String(64),  nullable=True)   # frontend session UUID


# ══════════════════════════════════════════════════════════════════════════════
#  LEGACY TEXT-BASED PREDICTION (BioBERT / Baseline)
# ══════════════════════════════════════════════════════════════════════════════

class Prediction(Base):
    """
    Legacy table: stores Baseline (Logistic Regression) predictions
    made on text-based MSKCC-style inputs. Kept for historical comparison.
    """
    __tablename__ = "predictions"

    id                      = Column(Integer, primary_key=True, index=True)
    gene                    = Column(String(50),  nullable=False, index=True)
    variation               = Column(String(100), nullable=True)
    clinical_text           = Column(Text,        nullable=True)
    predicted_class         = Column(Integer,     nullable=False)
    confidence              = Column(Float,       nullable=False)
    model_used              = Column(String(60),  nullable=False)
    probabilities           = Column(JSON,        nullable=True)
    risk_level              = Column(String(20),  nullable=True)
    clinical_interpretation = Column(Text,        nullable=True)
    recommendation          = Column(Text,        nullable=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at              = Column(DateTime, default=datetime.utcnow, index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  USERS
# ══════════════════════════════════════════════════════════════════════════════

class User(Base):
    """Registered user of the GeneMutate AI platform."""
    __tablename__ = "users"

    id            = Column(Integer, primary_key=True, index=True)
    email         = Column(String(120), unique=True, index=True, nullable=False)
    password_hash = Column(String(256), nullable=False)
    full_name     = Column(String(100), nullable=True)
    role          = Column(String(20),  nullable=False, default="user")  # user | admin
    is_active     = Column(Boolean,     default=True)
    created_at    = Column(DateTime,    default=datetime.utcnow)
    last_login    = Column(DateTime,    nullable=True)

    # Relationships
    wgs_predictions = relationship("WGSPrediction", back_populates="user")
    audit_logs      = relationship("AuditLog",      back_populates="user")


# ══════════════════════════════════════════════════════════════════════════════
#  AUDIT LOG
# ══════════════════════════════════════════════════════════════════════════════

class AuditLog(Base):
    """
    Tracks every significant user action (predictions, logins, downloads).
    Useful for clinical traceability and research paper methodology.
    """
    __tablename__ = "audit_log"

    id         = Column(Integer, primary_key=True, index=True)
    action     = Column(String(60),   nullable=False, index=True)
    # e.g. "wgs_predict", "compare", "download_json", "login", "logout"

    entity_id  = Column(Integer,  nullable=True)   # prediction ID or user ID
    detail     = Column(Text,     nullable=True)   # JSON-serialised extra info
    ip_address = Column(String(45), nullable=True)
    user_id    = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    user       = relationship("User", back_populates="audit_logs")
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
