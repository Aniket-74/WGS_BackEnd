"""
==============================================================================
  Health Router — /api/health
==============================================================================
  System health check covering all 3 model services + DB connectivity.
==============================================================================
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.wgs_service import wgs_service
from app.services.baseline_service import baseline_service
from app import schemas as api_schemas
import time

router = APIRouter()

_START_TIME = time.time()


@router.get("/", response_model=api_schemas.HealthResponse, summary="Full system health check")
def health_check(db: Session = Depends(get_db)):
    uptime = round(time.time() - _START_TIME, 2)

    # ── WGS Ensemble ──────────────────────────────────────────────────────────
    wgs_loaded = False
    wgs_error  = None
    try:
        wgs_loaded = wgs_service.is_loaded
        if not wgs_loaded:
            wgs_error = "Model files not found in wgs_model_outputs/"
    except Exception as e:
        wgs_error = str(e)

    # ── Baseline (LogReg) ────────────────────────────────────────────────────
    baseline_loaded = False
    baseline_error  = None
    try:
        baseline_loaded = baseline_service._model is not None
        if not baseline_loaded:
            baseline_error = "baseline_logreg.pkl not found"
    except Exception as e:
        baseline_error = str(e)

    # ── BioBERT (optional) ───────────────────────────────────────────────────
    biobert_loaded = False
    biobert_device = "N/A"
    try:
        from app.services.biobert_service import biobert_service
        biobert_loaded = biobert_service._model is not None
        biobert_device = str(biobert_service._device) if biobert_loaded else "N/A"
    except Exception:
        pass

    # ── Database ─────────────────────────────────────────────────────────────
    db_ok    = False
    db_error = None
    try:
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
        db_ok = True
    except Exception as e:
        db_error = str(e)

    # ── Overall status ────────────────────────────────────────────────────────
    # System is "healthy" if WGS (primary) + DB are up
    healthy = wgs_loaded and db_ok
    status  = "healthy" if healthy else "degraded"

    return {
        "status":         status,
        "uptime_seconds": uptime,
        "api_version":    "3.0.0",
        "primary_model":  "WGS-Ensemble (XGBoost+LightGBM+MLP)",
        "accuracy":       "97.33%",
        "models": {
            "wgs_ensemble": {
                "loaded":   wgs_loaded,
                "accuracy": "97.33%",
                "error":    wgs_error,
            },
            "baseline_logreg": {
                "loaded":   baseline_loaded,
                "accuracy": "59.55%",
                "error":    baseline_error,
            },
            "biobert_v5": {
                "loaded":   biobert_loaded,
                "accuracy": "78.00%",
                "device":   biobert_device,
            },
        },
        "database": {
            "connected": db_ok,
            "engine":    "SQLite",
            "error":     db_error,
        },
        "integrations": {
            "pubmed_ncbi": "enabled",
            "cache_ttl":   "6 hours",
        }
    }


@router.get("/ping", summary="Quick liveness probe (no DB check)")
def ping():
    """Lightweight liveness check — returns instantly."""
    return {"status": "ok", "timestamp": time.time()}
