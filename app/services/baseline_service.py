import os
import joblib
import numpy as np
import logging
from app.config import settings

logger = logging.getLogger(__name__)

class BaselineService:
    _instance = None
    _model = None
    _vectorizer = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(BaselineService, cls).__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        try:
            logger.info("Loading Baseline (Logistic Regression) model...")
            
            MODEL_PATH = settings.BASELINE_MODEL_PATH
            TFIDF_PATH = settings.TFIDF_PATH

            if not os.path.exists(MODEL_PATH):
                 logger.error(f"Baseline model missing at {MODEL_PATH}")
            if not os.path.exists(TFIDF_PATH):
                 logger.error(f"TF-IDF vectorizer missing at {TFIDF_PATH}")

            if os.path.exists(MODEL_PATH) and os.path.exists(TFIDF_PATH):
                self._model = joblib.load(MODEL_PATH)
                self._vectorizer = joblib.load(TFIDF_PATH)

                logger.info("Baseline model loaded successfully.")
            else:
                 logger.warning("Baseline model artifacts not found. Service will be unavailable.")

        except Exception as e:
            logger.error(f"Failed to load Baseline model: {e}")
            self._model = None

    def predict(self, gene: str, variation: str, text: str):
        if not self._model or not self._vectorizer:
            raise RuntimeError("Baseline model is not loaded.")

        input_text = f"{gene} {variation} {text}"
        
        features = self._vectorizer.transform([input_text])
        
        probs = self._model.predict_proba(features)[0]
        predicted_class_idx = np.argmax(probs)
        confidence = probs[predicted_class_idx]
        
        prob_dict = {str(i): float(p) for i, p in enumerate(probs)}
        
        # Check if model has classes_ attribute to map index to class label
        if hasattr(self._model, "classes_"):
             predicted_class = self._model.classes_[predicted_class_idx]
        else:
             predicted_class = predicted_class_idx

        return {
            "predicted_class": int(predicted_class),
            "predicted_label": f"Class {predicted_class}",
            "confidence": float(confidence),
            "probabilities": prob_dict,
            "model_used": "Baseline (LogReg)"
        }

baseline_service = BaselineService()
