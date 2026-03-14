from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import health, predictions, metrics, users
from app.routers import pubmed, genome_view
from app import predictor
from app.db.database import engine, Base
from app.services.wgs_service import wgs_service
from app.services.baseline_service import baseline_service
from fastapi.staticfiles import StaticFiles
from app.config import settings
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create tables
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="GeneMutate AI — WGS Classification API",
    description=(
        "AI-Powered Gene Mutation Classification for Cancer Detection "
        "Using Whole Genome Sequencing Data. "
        "Main model: XGBoost + LightGBM + MLP Ensemble (97.33% accuracy)."
    ),
    version="3.0.0"
)

# CORS - Allow frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers
app.include_router(health.router,       prefix="/api/health",       tags=["System"])
app.include_router(predictor.router,    prefix="/api/predict",      tags=["WGS Prediction"])
app.include_router(predictions.router,  prefix="/api/history",      tags=["History"])
app.include_router(metrics.router,      prefix="/api/metrics",      tags=["Metrics"])
app.include_router(pubmed.router,       prefix="/api/pubmed",       tags=["PubMed Research"])
app.include_router(genome_view.router,  prefix="/api/genome-view",  tags=["Genomic Visualisation"])

# Serve model artifacts (Confusion Matrix, Feature Importance)
artifacts_path = os.path.dirname(settings.WGS_METRICS_PATH)
if os.path.exists(artifacts_path):
    app.mount("/api/results", StaticFiles(directory=artifacts_path), name="results")

@app.on_event("startup")
async def startup_event():
    logger.info("=" * 60)
    logger.info("  GeneMutate AI — WGS Classification Platform v3.0")
    logger.info("=" * 60)

    # Preload WGS Ensemble (primary model)
    if wgs_service.is_loaded:
        logger.info("  WGS Ensemble (XGBoost+LightGBM+MLP) — LOADED (97.33%)")
    else:
        logger.warning("  WGS Ensemble NOT loaded — check wgs_model_outputs/")

    # Preload Baseline (secondary model)
    try:
        _ = baseline_service
        logger.info("  Baseline (LogReg) — LOADED (59.55%)")
    except Exception as e:
        logger.warning(f"  Baseline model not loaded: {e}")

    logger.info("  PubMed Service — READY (NCBI E-utilities)")
    logger.info("  API ready at http://localhost:8000")
    logger.info("  Swagger UI: http://localhost:8000/docs")

@app.get("/")
def root():
    return {
        "message": "GeneMutate AI — WGS Classification API is running.",
        "main_model": "WGS Ensemble (XGBoost + LightGBM + MLP)",
        "accuracy": "97.33%",
        "endpoints": {
            "wgs_predict":    "POST /api/predict/wgs",
            "compare":        "POST /api/predict/compare",
            "download_json":  "GET  /api/predict/download/{id}",
            "download_csv":   "GET  /api/predict/download-csv/{id}",
            "compare_stats":  "GET  /api/predict/comparison-stats",
            "pubmed":         "GET  /api/pubmed/articles?gene=BRCA1",
            "pubmed_related": "GET  /api/pubmed/related?gene=BRCA1&mutation_class=...",
            "pubmed_batch":   "POST /api/pubmed/batch",
            "history":        "GET  /api/history",
            "docs":           "GET  /docs",
        }
    }
