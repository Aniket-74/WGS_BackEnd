"""
==============================================================================
  Predictions / History Router — /api/history
==============================================================================
  Serves paginated history for both WGS and legacy Baseline predictions,
  plus detailed stats for the frontend dashboard.
==============================================================================
"""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.db.database import get_db
from app.db import models, schemas
from typing import Optional

router = APIRouter()


# ── WGS Prediction History ────────────────────────────────────────────────────

@router.get("/wgs", response_model=schemas.WGSPredictionListResponse,
            summary="Paginated WGS Ensemble prediction history")
def get_wgs_history(
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=15, ge=1, le=100),
    gene: Optional[str] = Query(None, description="Filter by gene name"),
    cancer_type: Optional[str] = Query(None, description="Filter by cancer type"),
    risk_level: Optional[str] = Query(None, description="Filter by risk level: High/Moderate/Low"),
    db: Session = Depends(get_db),
):
    skip  = (page - 1) * per_page
    query = db.query(models.WGSPrediction)

    if gene:
        query = query.filter(models.WGSPrediction.gene.ilike(f"%{gene}%"))
    if cancer_type:
        query = query.filter(models.WGSPrediction.cancer_type.ilike(f"%{cancer_type}%"))
    if risk_level:
        query = query.filter(models.WGSPrediction.risk_level == risk_level)

    total = query.count()
    items = query.order_by(models.WGSPrediction.created_at.desc()).offset(skip).limit(per_page).all()

    return {"total": total, "page": page, "per_page": per_page, "predictions": items}


# ── Legacy (Baseline / BioBERT) History ──────────────────────────────────────

@router.get("/", response_model=schemas.PredictionListResponse,
            summary="Paginated legacy (Baseline) prediction history")
def get_legacy_history(
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=15, ge=1, le=100),
    model: Optional[str] = Query(None, description="Filter by model name substring"),
    db: Session = Depends(get_db),
):
    skip  = (page - 1) * per_page
    query = db.query(models.Prediction)
    if model:
        query = query.filter(models.Prediction.model_used.ilike(f"%{model}%"))

    total = query.count()
    items = query.order_by(models.Prediction.created_at.desc()).offset(skip).limit(per_page).all()
    return {"total": total, "page": page, "per_page": per_page, "predictions": items}


# ── Stats Dashboard ───────────────────────────────────────────────────────────

@router.get("/stats", summary="Aggregated prediction statistics for dashboard")
def get_stats(db: Session = Depends(get_db)):
    # WGS counts
    wgs_total  = db.query(models.WGSPrediction).count()
    wgs_high   = db.query(models.WGSPrediction).filter(models.WGSPrediction.risk_level == "High").count()
    wgs_mod    = db.query(models.WGSPrediction).filter(models.WGSPrediction.risk_level == "Moderate").count()
    wgs_low    = db.query(models.WGSPrediction).filter(models.WGSPrediction.risk_level == "Low").count()

    # Top genes from WGS
    top_genes = (
        db.query(models.WGSPrediction.gene, func.count().label("count"))
        .group_by(models.WGSPrediction.gene)
        .order_by(func.count().desc())
        .limit(5)
        .all()
    )

    # Top cancer types from WGS
    top_cancers = (
        db.query(models.WGSPrediction.cancer_type, func.count().label("count"))
        .group_by(models.WGSPrediction.cancer_type)
        .order_by(func.count().desc())
        .limit(5)
        .all()
    )

    # Legacy model counts
    baseline_total = db.query(models.Prediction).filter(
        models.Prediction.model_used.ilike("%logreg%")
    ).count()

    return {
        "wgs_predictions":     wgs_total,
        "legacy_predictions":  baseline_total,
        "total_predictions":   wgs_total + baseline_total,
        "by_risk": {
            "High":     wgs_high,
            "Moderate": wgs_mod,
            "Low":      wgs_low,
        },
        "top_genes":         [{"gene": g, "count": c} for g, c in top_genes],
        "top_cancer_types":  [{"cancer_type": ct, "count": c} for ct, c in top_cancers],
        "models_used": {
            "WGS-Ensemble":   wgs_total,
            "Baseline-LogReg": baseline_total,
        }
    }


# ── Delete a single prediction ────────────────────────────────────────────────

@router.delete("/wgs/{prediction_id}", summary="Delete a WGS prediction record")
def delete_wgs_prediction(prediction_id: int, db: Session = Depends(get_db)):
    from fastapi import HTTPException
    record = db.query(models.WGSPrediction).filter(models.WGSPrediction.id == prediction_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"WGS prediction {prediction_id} not found.")
    db.delete(record)
    db.commit()
    return {"success": True, "message": f"WGS prediction {prediction_id} deleted."}
