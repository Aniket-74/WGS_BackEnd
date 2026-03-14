"""
==============================================================================
  Pydantic Schemas — Request / Response Models
==============================================================================
  Defines the data contracts for every API endpoint. Using strict Pydantic
  models ensures automatic validation, serialisation, and OpenAPI doc
  generation.
==============================================================================
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from datetime import datetime


# ═══════════════════════════════════════════════════════════════════════════
#  REQUEST MODELS
# ═══════════════════════════════════════════════════════════════════════════

class PredictionRequest(BaseModel):
    """Input payload for text-based (Baseline) prediction."""
    gene: str = Field(..., min_length=1, example="BRCA1")
    variation: str = Field(..., min_length=1, example="V600E")
    clinical_text: str = Field(..., min_length=10, example="This mutation has been associated with increased cancer risk.")


class WGSPredictionRequest(BaseModel):
    """Input payload for WGS Ensemble model — 17 structured genomic features."""
    # Categorical (Required Basic Info)
    gene: str                   = Field(..., example="BRCA1")
    chromosome: str             = Field(..., example="17")
    variant_type: str           = Field(..., example="SNP")
    clinical_text: Optional[str] = Field(None, example="Patient has a family history of breast cancer. Tumor shows aggressive growth.")
    domain_affected: Optional[str] = Field("Unknown", example="DNA_binding")

    # Numeric — deleteriousness scores (Optional with neutral defaults)
    sift_score: float           = Field(0.5, ge=0.0, le=1.0,   example=0.02)
    polyphen_score: float       = Field(0.5, ge=0.0, le=1.0,   example=0.95)
    cadd_score: float           = Field(15.0, ge=0.0, le=100.0, example=28.5)
    gerp_score: float           = Field(0.0, ge=-12.0, le=10.0, example=4.8)
    aa_conservation: float      = Field(0.5, ge=0.0, le=1.0,  example=0.92)

    # Numeric — genomic / clinical (Optional with defaults)
    position: int               = Field(50000000, ge=1,     example=43094692)
    tumor_expression_fc: float  = Field(0.0,            example=-2.5)
    normal_expression: float    = Field(4.0, ge=0.0,   example=4.5)
    vaf: float                  = Field(0.4, ge=0.0, le=1.0, example=0.42)
    read_depth: int             = Field(100, ge=1,      example=120)
    copy_number: float          = Field(2.0, ge=0.0,   example=1.0)
    is_hotspot: int             = Field(0, ge=0, le=1, example=1)

    class Config:
        json_schema_extra = {
            "example": {
                "gene": "BRCA1", "chromosome": "17",
                "variant_type": "SNP", "domain_affected": "DNA_binding",
                "clinical_text": "High-risk patient history.",
                "sift_score": 0.02, "polyphen_score": 0.95,
                "cadd_score": 28.5, "gerp_score": 4.8, "aa_conservation": 0.92,
                "position": 43094692, "tumor_expression_fc": -2.5,
                "normal_expression": 4.5, "vaf": 0.42,
                "read_depth": 120, "copy_number": 1.0, "is_hotspot": 1
            }
        }


# ═══════════════════════════════════════════════════════════════════════════
#  RESPONSE MODELS
# ═══════════════════════════════════════════════════════════════════════════

class PredictionResult(BaseModel):
    """Single model prediction output (Baseline / BioBERT)."""
    id: Optional[int] = None
    gene: str
    variation: str
    predicted_class: int
    confidence: float
    risk_level: str
    clinical_interpretation: str
    recommendation: str
    model_used: str
    probabilities: Dict[str, float]
    created_at: datetime


class IndividualModelProb(BaseModel):
    prob:   float
    weight: float


class WGSPredictionResult(BaseModel):
    """Full WGS Ensemble prediction output — includes input context for history display."""
    # Input context (populated from DB record)
    id:                       Optional[int]   = None
    gene:                     Optional[str]   = None
    chromosome:               Optional[str]   = None
    clinical_text:            Optional[str]   = None
    vaf:                      Optional[float] = None
    # Prediction outputs
    predicted_class:          int
    predicted_label:          str
    confidence:               float
    risk_level:               str
    clinical_interpretation:  str
    recommendation:           str
    model_used:               str
    model_accuracy:           str
    probabilities:            Dict[str, float]
    individual_models:        Dict[str, IndividualModelProb]
    created_at:               datetime


class PredictionResponse(BaseModel):
    success: bool = True
    prediction: PredictionResult


class WGSPredictionResponse(BaseModel):
    success: bool = True
    prediction: WGSPredictionResult


class CompareResponse(BaseModel):
    """Side-by-side: WGS Ensemble (97.33%) vs Baseline (59.55%)."""
    success:              bool = True
    wgs:                  Optional[WGSPredictionResult] = None
    baseline:             Optional[PredictionResult]    = None
    agreement:            bool
    accuracy_improvement: str = ""   # e.g. "+37.78%"


# ── Metrics ───────────────────────────────────────────────────────────────

class ModelMetrics(BaseModel):
    model_name: str
    accuracy:            Optional[float] = None
    precision_macro:     Optional[float] = None
    precision_weighted:  Optional[float] = None
    recall_macro:        Optional[float] = None
    recall_weighted:     Optional[float] = None
    f1_macro:            Optional[float] = None
    f1_weighted:         Optional[float] = None
    mcc:                 Optional[float] = None
    log_loss:            Optional[float] = None
    extra:               Optional[dict]  = None


class MetricsCompareResponse(BaseModel):
    wgs:      Optional[ModelMetrics] = None
    baseline: Optional[ModelMetrics] = None
    biobert:  Optional[ModelMetrics] = None


# ── Health ────────────────────────────────────────────────────────────────

class ModelStatus(BaseModel):
    loaded:   bool
    accuracy: Optional[str] = None
    device:   Optional[str] = None
    error:    Optional[str] = None


class HealthResponse(BaseModel):
    status:          str
    uptime_seconds:  float
    models:          Dict[str, ModelStatus]
    database:        Optional[Dict] = None
    integrations:    Optional[Dict] = None
    api_version:     str


# ── Errors ────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    success: bool = False
    error:   str
    detail:  Optional[str] = None
