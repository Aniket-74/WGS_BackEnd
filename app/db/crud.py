from sqlalchemy.orm import Session
from app.db import models, schemas
import json

# Prediction CRUD
def create_prediction(db: Session, prediction: schemas.PredictionCreate):
    db_prediction = models.Prediction(
        gene=prediction.gene,
        variation=prediction.variation,
        clinical_text=prediction.clinical_text,
        predicted_class=prediction.predicted_class,
        confidence=prediction.confidence,
        model_used=prediction.model_used,
        probabilities=prediction.probabilities,
        risk_level=prediction.risk_level
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    return db_prediction

def get_predictions(db: Session, skip: int = 0, limit: int = 100, model_filter: str = None):
    query = db.query(models.Prediction)
    if model_filter:
        # Simple case-insensitive match for model name (e.g. "biobert")
        query = query.filter(models.Prediction.model_used.ilike(f"%{model_filter}%"))
    
    return query.order_by(models.Prediction.created_at.desc()).offset(skip).limit(limit).all()

def get_prediction_count(db: Session):
    return db.query(models.Prediction).count()

def get_prediction_stats(db: Session):
    # Total count
    total = db.query(models.Prediction).count()
    
    # Count by model
    biobert_count = db.query(models.Prediction).filter(models.Prediction.model_used.ilike("%biobert%")).count()
    baseline_count = db.query(models.Prediction).filter(models.Prediction.model_used.ilike("%baseline%")).count()
    
    return {
        "total_predictions": total,
        "by_model": {
            "BioBERT": biobert_count,
            "Baseline": baseline_count
        }
    }

# User CRUD (Minimal implementation as requested)
def get_user(db: Session, user_id: int):
    return db.query(models.User).filter(models.User.id == user_id).first()

def get_user_by_email(db: Session, email: str):
    return db.query(models.User).filter(models.User.email == email).first()

def create_user(db: Session, user: schemas.UserCreate):
    fake_hashed_password = user.password + "notreallyhashed"
    db_user = models.User(email=user.email, password_hash=fake_hashed_password)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user
