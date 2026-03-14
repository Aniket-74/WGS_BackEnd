"""
==============================================================================
  DB-layer Pydantic Schemas — WGS Mutation Classification Platform
==============================================================================
  Separate from api/schemas.py — these are used only for DB serialisation
  and internal CRUD operations.
==============================================================================
"""

from pydantic import BaseModel, ConfigDict, EmailStr, Field
from datetime import datetime
from typing import Optional, Dict, List


# ══════════════════════════════════════════════════════════════════════════════
#  WGS PREDICTION SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class WGSPredictionCreate(BaseModel):
    """Used internally by predictor to save a WGS result to DB."""
    # Genomic inputs
    gene: str
    chromosome: str
    variant_type: str
    domain_affected: Optional[str] = None
    cancer_type: str
    position: Optional[int] = None
    sift_score: Optional[float] = None
    polyphen_score: Optional[float] = None
    cadd_score: Optional[float] = None
    gerp_score: Optional[float] = None
    aa_conservation: Optional[float] = None
    tumor_expression_fc: Optional[float] = None
    normal_expression: Optional[float] = None
    vaf: Optional[float] = None
    read_depth: Optional[int] = None
    copy_number: Optional[float] = None
    is_hotspot: Optional[int] = None

    # Prediction outputs
    predicted_class:         int
    predicted_label:         str
    confidence:              float
    risk_level:              str
    clinical_interpretation: str
    recommendation:          str
    model_used:              str = "WGS-Ensemble (XGBoost+LightGBM+MLP)"
    model_accuracy:          str = "97.33%"
    probabilities:           Dict[str, float]
    individual_models:       Optional[Dict] = None
    user_id:                 Optional[int] = None
    session_id:              Optional[str] = None


class WGSPredictionOut(BaseModel):
    """Full WGS prediction record returned from DB."""
    id: int
    gene: str
    chromosome: str
    variant_type: str
    cancer_type: str
    predicted_class: int
    predicted_label: str
    confidence: float
    risk_level: str
    clinical_interpretation: Optional[str] = None
    recommendation: Optional[str] = None
    model_used: str
    model_accuracy: str
    probabilities: Optional[Dict[str, float]] = None
    individual_models: Optional[Dict] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class WGSPredictionListResponse(BaseModel):
    total:       int
    page:        int
    per_page:    int
    predictions: List[WGSPredictionOut]


# ══════════════════════════════════════════════════════════════════════════════
#  LEGACY PREDICTION SCHEMAS (Baseline / text-based)
# ══════════════════════════════════════════════════════════════════════════════

class PredictionBase(BaseModel):
    gene:          str
    variation:     str
    clinical_text: str


class PredictionRequest(PredictionBase):
    pass


class PredictionCreate(PredictionBase):
    model_used:              str
    predicted_class:         int
    confidence:              float
    probabilities:           Dict[str, float]
    risk_level:              str
    clinical_interpretation: str
    recommendation:          str


class PredictionOut(PredictionBase):
    id:                      int
    predicted_class:         int
    confidence:              float
    probabilities:           Dict[str, float]
    risk_level:              str
    clinical_interpretation: Optional[str] = None
    recommendation:          Optional[str] = None
    model_used:              str
    created_at:              datetime

    model_config = ConfigDict(from_attributes=True)


class PredictionListResponse(BaseModel):
    total:       int
    page:        int
    per_page:    int
    predictions: List[PredictionOut]


class PredictionStats(BaseModel):
    total_predictions: int
    wgs_predictions:   int
    by_model:          Dict[str, int]
    by_risk:           Dict[str, int]
    by_cancer_type:    Dict[str, int]


# ══════════════════════════════════════════════════════════════════════════════
#  USER SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class UserCreate(BaseModel):
    email:     str
    password:  str
    full_name: Optional[str] = None
    role:      str = "user"


class UserOut(BaseModel):
    id:         int
    email:      str
    full_name:  Optional[str] = None
    role:       str
    is_active:  bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LoginRequest(BaseModel):
    email:    str
    password: str


class LoginResponse(BaseModel):
    success:   bool = True
    user:      UserOut
    token:     Optional[str] = None
    message:   str = "Login successful"


# ══════════════════════════════════════════════════════════════════════════════
#  AUDIT LOG SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class AuditLogOut(BaseModel):
    id:         int
    action:     str
    entity_id:  Optional[int]  = None
    detail:     Optional[str]  = None
    ip_address: Optional[str]  = None
    user_id:    Optional[int]  = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
