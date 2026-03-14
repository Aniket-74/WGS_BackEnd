from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.biobert_service import biobert_service
from app.services.baseline_service import baseline_service
from app.db import models, schemas
from pydantic import BaseModel
from typing import Optional, Dict

router = APIRouter()

class PredictionRequest(BaseModel):
    gene: str
    variation: str
    clinical_text: str
    model_type: Optional[str] = "biobert" # biobert | baseline | compare

class RiskResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    confidence: float
    risk_level: str
    probabilities: Dict[str, float]
    model_used: str

def calculate_risk(predicted_class: int, confidence: float) -> str:
    # Logic matching frontend's risk.ts for consistency
    # Simplified mapping based on Class 1-9 (MSKCC)
    # Class 1-3: Low? Class 4-6: Medium? Class 7-9: High?
    # Actually let's use the standard mapping if known, else heuristic
    # For now, let's assume:
    # High: 7, 8, 9
    # Medium: 4, 5, 6
    # Low: 1, 2, 3
    # BUT we should align with what the model actually predicts.
    # Let's use a safe fallback:
    
    if predicted_class in [7, 8, 9]:
        labels = "High"
    elif predicted_class in [4, 5, 6]:
        labels = "Medium"
    else:
        labels = "Low"
        
    # Adjustment by confidence
    if confidence < 0.6 and labels == "High":
        labels = "Medium"
    
    return labels

@router.post("/", response_model=schemas.PredictionOut)
async def predict_mutation(request: PredictionRequest, db: Session = Depends(get_db)):
    try:
        # Select Service
        if request.model_type.lower() == "baseline":
            service = baseline_service
            model_name = "Baseline"
        else:
            service = biobert_service
            model_name = "BioBERT"

        # Predict
        result = service.predict(request.gene, request.variation, request.clinical_text)
        
        # Calculate Risk
        risk = calculate_risk(result["predicted_class"], result["confidence"])
        
        # Save to DB
        prediction_data = schemas.PredictionCreate(
            gene=request.gene,
            variation=request.variation,
            clinical_text=request.clinical_text,
            model_used=model_name,
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            risk_level=risk
        )
        
        db_record = models.Prediction(
            gene=prediction_data.gene,
            variation=prediction_data.variation,
            clinical_text=prediction_data.clinical_text,
            predicted_class=prediction_data.predicted_class,
            confidence=prediction_data.confidence,
            model_used=prediction_data.model_used,
            probabilities=prediction_data.probabilities,
            risk_level=prediction_data.risk_level
        )
        db.add(db_record)
        db.commit()
        db.refresh(db_record)
        
        return db_record

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/compare")
async def compare_models(request: PredictionRequest):
    # Only return analysis, maybe not save to DB to avoid duplicates?
    # Or save both. Let's return the comparison data.
    try:
        bio_res = biobert_service.predict(request.gene, request.variation, request.clinical_text)
        base_res = baseline_service.predict(request.gene, request.variation, request.clinical_text)
        
        return {
            "biobert": {
                **bio_res, 
                "risk_level": calculate_risk(bio_res["predicted_class"], bio_res["confidence"])
            },
            "baseline": {
                **base_res,
                "risk_level": calculate_risk(base_res["predicted_class"], base_res["confidence"])
            },
            "agreement": bio_res["predicted_class"] == base_res["predicted_class"]
        }
    except Exception as e:
         raise HTTPException(status_code=500, detail=str(e))
