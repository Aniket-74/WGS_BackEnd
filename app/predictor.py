"""
==============================================================================
  Predictor Router — WGS Ensemble + Baseline endpoints
==============================================================================
  Endpoints:
    POST /api/predict/wgs       → WGS Ensemble (97.33%) — MAIN MODEL
    POST /api/predict/classic   → Baseline Logistic Regression (59.55%)
    POST /api/predict/compare   → Side-by-side WGS vs Baseline
    GET  /api/predict/download/{id}      → Download JSON report
    GET  /api/predict/download-csv/{id}  → Download CSV report
    GET  /api/predict/comparison-stats   → Aggregated model comparison stats
==============================================================================
"""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.wgs_service import wgs_service
from app.services.baseline_service import baseline_service
from app.db import models
from app import schemas as api_schemas
from app.db import schemas as db_schemas
from datetime import datetime
import logging, json, io, csv

router = APIRouter()
logger = logging.getLogger(__name__)

# ── Known comparison benchmarks ───────────────────────────────────────────────
MODEL_BENCHMARK = {
    "WGS-Ensemble":    {"accuracy": 97.33, "f1_macro": 97.70, "mcc": 0.9694},
    "Baseline-LogReg": {"accuracy": 59.55, "f1_macro": 42.55, "mcc": 0.41},
    "BioBERT-V5":      {"accuracy": 78.00, "f1_macro": 76.00, "mcc": 0.74},
}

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


# ── Helpers ───────────────────────────────────────────────────────────────────

def calculate_risk_level(predicted_class: int, confidence: float) -> str:
    # Synchronized with WGS model (1-indexed mapping)
    # 1: LoF, 2: GoF, 4: Oncogenic, 5: Tumor Suppressor, 6: Drug Resistance, 9: Structural
    HIGH = {1, 2, 4, 5, 6, 9}
    # 7: Splicing, 8: CNV
    MODERATE = {7, 8}
    # 3: Neutral
    return "High" if predicted_class in HIGH else ("Moderate" if predicted_class in MODERATE else "Low")


def generate_medical_info(risk_level: str):
    info = {
        "High":     ("Clinically significant mutation detected via WGS genomic analysis.",
                     "Urgent oncology consultation and targeted therapy evaluation recommended."),
        "Moderate": ("Moderate genomic impact. Further functional assays advised.",
                     "Schedule follow-up clinical assessment within 3 months."),
        "Low":      ("Neutral passenger variant. No immediate functional impact predicted.",
                     "Continue routine genomic surveillance."),
    }
    return info.get(risk_level, ("Unknown risk.", "Consult a clinician."))


def map_db_to_api(rec: models.Prediction) -> api_schemas.PredictionResult:
    return api_schemas.PredictionResult(
        id=rec.id, gene=rec.gene, variation=rec.variation,
        predicted_class=rec.predicted_class, confidence=rec.confidence,
        risk_level=rec.risk_level, clinical_interpretation=rec.clinical_interpretation,
        recommendation=rec.recommendation, model_used=rec.model_used,
        probabilities=rec.probabilities, created_at=rec.created_at
    )


# ══════════════════════════════════════════════════════════════════════════════
#  1. WGS ENSEMBLE — MAIN MODEL (97.33%)
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/wgs", response_model=api_schemas.WGSPredictionResponse,
             summary="WGS Ensemble Prediction (97.33% accuracy)")
async def predict_wgs(
    request: api_schemas.WGSPredictionRequest,
    db: Session = Depends(get_db)
):
    """
    Classify a genomic variant using the WGS Ensemble model
    (XGBoost 40% + LightGBM 35% + MLP 25%).
    Returns mutation class, confidence, risk level, and per-class probabilities.
    All 17 genomic features are persisted to the wgs_predictions table.
    """
    try:
        logger.info(f"WGS prediction: gene={request.gene}, chr={request.chromosome}")

        features = request.model_dump()
        # Internal default as model was trained with this feature
        features["cancer_type"] = "Other"
        result   = wgs_service.predict(features)

        # ── Save ALL 17 input features + result to WGSPrediction table ────────
        db_record = models.WGSPrediction(
            # Categorical genomic inputs
            gene            = request.gene,
            chromosome      = request.chromosome,
            variant_type    = request.variant_type,
            domain_affected = request.domain_affected,
            cancer_type     = "Other",
            clinical_text   = request.clinical_text,
            # Numeric genomic inputs
            position             = request.position,
            sift_score           = request.sift_score,
            polyphen_score       = request.polyphen_score,
            cadd_score           = request.cadd_score,
            gerp_score           = request.gerp_score,
            aa_conservation      = request.aa_conservation,
            tumor_expression_fc  = request.tumor_expression_fc,
            normal_expression    = request.normal_expression,
            vaf                  = request.vaf,
            read_depth           = request.read_depth,
            copy_number          = request.copy_number,
            is_hotspot           = request.is_hotspot,
            # Prediction outputs
            predicted_class         = result["predicted_class"],
            predicted_label         = result["predicted_label"],
            confidence              = result["confidence"],
            risk_level              = result["risk_level"],
            clinical_interpretation = result["clinical_interpretation"],
            recommendation          = result["recommendation"],
            model_used              = result["model_used"],
            model_accuracy          = result["model_accuracy"],
            probabilities           = result["probabilities"],
            individual_models       = result["individual_models"],
        )
        db.add(db_record)
        db.commit()
        db.refresh(db_record)

        prediction_out = api_schemas.WGSPredictionResult(
            id=db_record.id,
            gene=request.gene,
            chromosome=request.chromosome,
            clinical_text=request.clinical_text,
            vaf=request.vaf,
            predicted_class=result["predicted_class"],
            predicted_label=result["predicted_label"],
            confidence=result["confidence"],
            risk_level=result["risk_level"],
            clinical_interpretation=result["clinical_interpretation"],
            recommendation=result["recommendation"],
            model_used=result["model_used"],
            model_accuracy=result["model_accuracy"],
            probabilities=result["probabilities"],
            individual_models={
                k: api_schemas.IndividualModelProb(**v)
                for k, v in result["individual_models"].items()
            },
            created_at=db_record.created_at,
        )
        return {"success": True, "prediction": prediction_out}

    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"WGS prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
#  2. CLASSIC / BASELINE (59.55%)
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/classic", response_model=api_schemas.PredictionResponse,
             summary="Baseline Logistic Regression (59.55% accuracy)")
async def predict_classic(
    request: db_schemas.PredictionRequest,
    db: Session = Depends(get_db)
):
    """Text-based Baseline Logistic Regression on MSKCC TF-IDF features."""
    try:
        logger.info(f"Baseline prediction: gene={request.gene}")
        result = baseline_service.predict(request.gene, request.variation, request.clinical_text)

        risk = calculate_risk_level(result["predicted_class"], result["confidence"])
        interpretation, rec = generate_medical_info(risk)

        db_record = models.Prediction(
            gene=request.gene, variation=request.variation,
            clinical_text=request.clinical_text,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            model_used="Baseline (LogReg)",
            probabilities=result["probabilities"],
            risk_level=risk,
            clinical_interpretation=interpretation,
            recommendation=rec,
        )
        db.add(db_record)
        db.commit()
        db.refresh(db_record)
        return {"success": True, "prediction": map_db_to_api(db_record)}

    except Exception as e:
        logger.error(f"Baseline prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
#  3. COMPARE — WGS vs BASELINE (live, side-by-side)
# ══════════════════════════════════════════════════════════════════════════════

@router.post("/compare", response_model=api_schemas.CompareResponse,
             summary="Compare WGS Ensemble vs Baseline side-by-side")
async def compare_models(
    request: api_schemas.WGSPredictionRequest,
    db: Session = Depends(get_db)
):
    """
    Runs both the WGS Ensemble and the Baseline Logistic Regression on the
    same variant and returns their predictions side-by-side.
    """
    try:
        features = request.model_dump()
        wgs_res  = wgs_service.predict(features)

        # Baseline uses a text proxy constructed from WGS fields
        text_proxy = (
            f"Gene {request.gene} on chromosome {request.chromosome}. "
            f"Variant type: {request.variant_type}. "
            f"VAF: {request.vaf}. CADD: {request.cadd_score}. "
            f"Cancer type: {request.cancer_type}."
        )
        try:
            base_res  = baseline_service.predict(request.gene, request.variant_type, text_proxy)
            base_risk = calculate_risk_level(base_res["predicted_class"], base_res["confidence"])
            base_int, base_rec = generate_medical_info(base_risk)
        except Exception:
            base_res = None

        now = datetime.utcnow()

        wgs_out = api_schemas.WGSPredictionResult(
            id=None,
            gene=request.gene,
            chromosome=request.chromosome,
            cancer_type=request.cancer_type,
            vaf=request.vaf,
            predicted_class=wgs_res["predicted_class"],
            predicted_label=wgs_res["predicted_label"],
            confidence=wgs_res["confidence"],
            risk_level=wgs_res["risk_level"],
            clinical_interpretation=wgs_res["clinical_interpretation"],
            recommendation=wgs_res["recommendation"],
            model_used=wgs_res["model_used"],
            model_accuracy=wgs_res["model_accuracy"],
            probabilities=wgs_res["probabilities"],
            individual_models={
                k: api_schemas.IndividualModelProb(**v)
                for k, v in wgs_res["individual_models"].items()
            },
            created_at=now,
        )

        baseline_out = None
        agreement    = False
        if base_res:
            baseline_out = api_schemas.PredictionResult(
                gene=request.gene,
                variation=request.variant_type,
                predicted_class=base_res["predicted_class"],
                confidence=base_res["confidence"],
                risk_level=base_risk,
                clinical_interpretation=base_int,
                recommendation=base_rec,
                model_used="Baseline (LogReg)",
                probabilities=base_res["probabilities"],
                created_at=now,
            )
            agreement = (wgs_res["predicted_class"] == base_res["predicted_class"])

        return {
            "success":              True,
            "wgs":                  wgs_out,
            "baseline":             baseline_out,
            "agreement":            agreement,
            "accuracy_improvement": "+37.78% (97.33% vs 59.55%)",
        }

    except Exception as e:
        logger.error(f"Compare error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════════════════
#  4. DOWNLOAD REPORT (tries WGSPrediction first, then legacy Prediction)
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/download/{prediction_id}",
            summary="Download prediction report as JSON")
async def download_report(prediction_id: int, db: Session = Depends(get_db)):
    """Return a past WGS or legacy prediction as a downloadable JSON report."""

    wgs_rec = db.query(models.WGSPrediction).filter(
        models.WGSPrediction.id == prediction_id
    ).first()

    if wgs_rec:
        report = {
            "report_title":  "WGS Gene Mutation Classification Report",
            "generated_at":  datetime.utcnow().isoformat(),
            "project":       "AI-Powered Gene Mutation Classification Using WGS Data",
            "prediction_id": wgs_rec.id,
            "gene":            wgs_rec.gene,
            "chromosome":      wgs_rec.chromosome,
            "cancer_type":     wgs_rec.cancer_type,
            "variant_type":    wgs_rec.variant_type,
            "vaf":             wgs_rec.vaf,
            "predicted_class": wgs_rec.predicted_class,
            "predicted_label": wgs_rec.predicted_label,
            "confidence_pct":  f"{wgs_rec.confidence * 100:.2f}%",
            "risk_level":      wgs_rec.risk_level,
            "clinical_interpretation": wgs_rec.clinical_interpretation,
            "recommendation":          wgs_rec.recommendation,
            "model_used":              wgs_rec.model_used,
            "probabilities":           wgs_rec.probabilities,
            "individual_models":       wgs_rec.individual_models,
            "timestamp":               wgs_rec.created_at.isoformat(),
            "model_benchmarks": {
                "WGS_Ensemble_accuracy": "97.33%",
                "Baseline_accuracy":     "59.55%",
                "improvement":           "+37.78%",
            },
        }
    else:
        record = db.query(models.Prediction).filter(
            models.Prediction.id == prediction_id
        ).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Prediction {prediction_id} not found.")
        report = {
            "report_title":    "Gene Mutation Classification Report (Legacy)",
            "generated_at":    datetime.utcnow().isoformat(),
            "prediction_id":   record.id,
            "gene":            record.gene,
            "variation":       record.variation,
            "predicted_class": record.predicted_class,
            "predicted_label": CLASS_NAMES[record.predicted_class - 1]
                               if 1 <= record.predicted_class <= 9 else "Unknown",
            "confidence_pct":  f"{record.confidence * 100:.2f}%",
            "risk_level":      record.risk_level,
            "model_used":      record.model_used,
            "probabilities":   record.probabilities,
            "timestamp":       record.created_at.isoformat(),
        }

    json_bytes = json.dumps(report, indent=4).encode("utf-8")
    filename   = f"wgs_report_pred_{prediction_id}.json"
    return StreamingResponse(
        io.BytesIO(json_bytes),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@router.get("/download-csv/{prediction_id}",
            summary="Download prediction report as CSV")
async def download_csv(prediction_id: int, db: Session = Depends(get_db)):
    """Return a past WGS or legacy prediction as a flat CSV row."""

    wgs_rec = db.query(models.WGSPrediction).filter(
        models.WGSPrediction.id == prediction_id
    ).first()

    output = io.StringIO()
    writer = csv.writer(output)

    if wgs_rec:
        writer.writerow([
            "ID", "Gene", "Chromosome", "Cancer Type", "Variant Type", "VAF",
            "Predicted Class", "Predicted Label", "Confidence", "Risk Level",
            "Model Used", "Clinical Interpretation", "Recommendation", "Timestamp"
        ])
        writer.writerow([
            wgs_rec.id, wgs_rec.gene, wgs_rec.chromosome,
            wgs_rec.cancer_type, wgs_rec.variant_type, wgs_rec.vaf,
            wgs_rec.predicted_class, wgs_rec.predicted_label,
            f"{wgs_rec.confidence * 100:.2f}%",
            wgs_rec.risk_level, wgs_rec.model_used,
            wgs_rec.clinical_interpretation, wgs_rec.recommendation,
            wgs_rec.created_at.isoformat()
        ])
    else:
        record = db.query(models.Prediction).filter(
            models.Prediction.id == prediction_id
        ).first()
        if not record:
            raise HTTPException(status_code=404, detail=f"Prediction {prediction_id} not found.")
        writer.writerow([
            "ID", "Gene", "Variation", "Predicted Class", "Predicted Label",
            "Confidence", "Risk Level", "Model Used",
            "Clinical Interpretation", "Recommendation", "Timestamp"
        ])
        writer.writerow([
            record.id, record.gene, record.variation,
            record.predicted_class,
            CLASS_NAMES[record.predicted_class - 1] if 1 <= record.predicted_class <= 9 else "?",
            f"{record.confidence * 100:.2f}%",
            record.risk_level, record.model_used,
            record.clinical_interpretation, record.recommendation,
            record.created_at.isoformat()
        ])

    output.seek(0)
    filename = f"wgs_report_pred_{prediction_id}.csv"
    return StreamingResponse(
        io.StringIO(output.getvalue()),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# ══════════════════════════════════════════════════════════════════════════════
#  5. MODEL COMPARISON STATS
# ══════════════════════════════════════════════════════════════════════════════

@router.get("/comparison-stats",
            summary="Return model performance comparison benchmarks")
async def comparison_stats():
    """
    Returns pre-computed accuracy, F1, and MCC metrics for all models
    in the project for frontend comparison charts/tables.
    """
    return {
        "success": True,
        "models": [
            {
                "name":     "Baseline (Logistic Regression)",
                "accuracy": 59.55,
                "f1_macro": 42.55,
                "mcc":      0.41,
                "dataset":  "MSKCC (TF-IDF Text)",
                "color":    "#ef4444"
            },
            {
                "name":     "BioBERT V5 (NLP)",
                "accuracy": 78.00,
                "f1_macro": 76.00,
                "mcc":      0.74,
                "dataset":  "MSKCC (Full Clinical Text)",
                "color":    "#f59e0b"
            },
            {
                "name":     "WGS Ensemble (Proposed)",
                "accuracy": 97.33,
                "f1_macro": 97.70,
                "mcc":      0.96,
                "dataset":  "Custom WGS Genomic Dataset",
                "color":    "#22c55e"
            },
        ],
        "best_model":   "WGS Ensemble (XGBoost + LightGBM + MLP)",
        "improvement":  "+37.78% over Baseline",
        "dataset_size": 9000,
        "num_classes":  9,
        "cancer_types": 15,
    }
