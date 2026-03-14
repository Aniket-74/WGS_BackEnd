import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import joblib
import logging
from app.config import settings
from app.services.biobert_model import BioBERTClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BioBERTService:
    _instance = None
    _model = None
    _tokenizer = None
    _label_encoder = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(BioBERTService, cls).__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _load_model(self):
        try:
            logger.info("Loading BioBERT model...")
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Using device: {self._device}")

            # Load paths from settings
            MODEL_PATH = settings.BIOBERT_MODEL_PATH
            TOKENIZER_PATH = settings.BIOBERT_TOKENIZER_PATH
            LABEL_ENCODER_PATH = settings.BIOBERT_LABEL_ENCODER_PATH

            # Load Label Encoder
            if os.path.exists(LABEL_ENCODER_PATH):
                try:
                    self._label_encoder = joblib.load(LABEL_ENCODER_PATH)
                    logger.info("Label encoder loaded.")
                except Exception as e:
                    logger.warning(f"Failed to load label encoder with joblib: {e}. Trying pickle...")
                    with open(LABEL_ENCODER_PATH, "rb") as f:
                        import pickle
                        self._label_encoder = pickle.load(f)
                    logger.info("Label encoder loaded with pickle.")
            else:
                logger.warning(f"Label encoder not found at {LABEL_ENCODER_PATH}. Using numbered classes.")

            # Load Tokenizer
            # If local tokenizer directory exists, load from it, else load from hub
            if os.path.exists(TOKENIZER_PATH):
                logger.info(f"Loading tokenizer from {TOKENIZER_PATH}")
                self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
            else:
                 logger.info(f"Loading tokenizer from Hub ({settings.BIOBERT_MODEL_NAME})")
                 self._tokenizer = AutoTokenizer.from_pretrained(settings.BIOBERT_MODEL_NAME)

            # Initialize Model Architecture
            self._model = BioBERTClassifier(
                num_classes=settings.NUM_CLASSES, 
                dropout=settings.DROPOUT_RATE
            )

            # Load State Dict
            if os.path.exists(MODEL_PATH):
                logger.info(f"Loading weights from {MODEL_PATH}")
                # Use weights_only=False to avoid issues with some torch versions/saves
                try:
                    state_dict = torch.load(MODEL_PATH, map_location=self._device, weights_only=False)
                except TypeError:
                    # Older torch versions don't have weights_only
                    state_dict = torch.load(MODEL_PATH, map_location=self._device)
                
                self._model.load_state_dict(state_dict)
            else:
                logger.error(f"Model weights not found at {MODEL_PATH}")
                raise FileNotFoundError(f"Model weights missing: {MODEL_PATH}")

            self._model.to(self._device)
            self._model.eval()
            
            logger.info("BioBERT model loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load BioBERT model: {e}")
            self._model = None
            # We don't raise here to allow backend to start even if model fails (health check will show degraded)
            # But for production, maybe we should raise. existing code raised, let's keep it robust.
            pass 

    def predict(self, gene: str, variation: str, text: str):
        if not self._model:
            raise RuntimeError("BioBERT model is not loaded.")

        input_text = f"{gene} {variation} {text}"

        inputs = self._tokenizer(
            input_text,
            return_tensors="pt",
            max_length=settings.MAX_LEN,
            truncation=True,
            padding="max_length"
        )

        input_ids = inputs["input_ids"].to(self._device)
        attention_mask = inputs["attention_mask"].to(self._device)

        with torch.no_grad():
            logits = self._model(input_ids, attention_mask=attention_mask)
            probs = F.softmax(logits, dim=1)
            
        confidence, predicted_class_idx = torch.max(probs, dim=1)
        confidence = confidence.item()
        predicted_class_idx = predicted_class_idx.item()

        predicted_label = f"Class {predicted_class_idx}" 
        # In MSKCC, classes are 1-9. Model outputs 0-8. map properly.
        # Check label encoder classes. If they are [1, 2...9], then index 0 -> Class 1.
        if self._label_encoder:
             try:
                # If label encoder transforms specific strings, use it.
                # Usually for MSKCC, classes are integers 1-9.
                predicted_label = str(self._label_encoder.inverse_transform([predicted_class_idx])[0])
             except:
                pass

        all_probs = probs.cpu().numpy()[0]
        prob_dict = {str(i): float(p) for i, p in enumerate(all_probs)}

        return {
            "predicted_class": int(predicted_label) if predicted_label.isdigit() else predicted_class_idx, 
            "predicted_label": f"Class {predicted_label}",
            "confidence": float(confidence),
            "probabilities": prob_dict,
            "model_used": "BioBERT"
        }

biobert_service = BioBERTService()
