# Gene Mutation Classification — FastAPI Backend

Production-ready REST API for AI-powered gene mutation classification using BioBERT V3 and Logistic Regression baseline models.

## Quick Start

```bash
cd backend
pip install -r requirements.txt
python -m app.main
```

The API will be available at `http://localhost:8000`.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/docs` | GET | Swagger UI (interactive docs) |
| `/redoc` | GET | ReDoc documentation |
| `/api/health` | GET | Health check & model status |
| `/api/predict/biobert` | POST | Predict with BioBERT V3 |
| `/api/predict/baseline` | POST | Predict with Logistic Regression |
| `/api/predict/compare` | POST | Compare both models |
| `/api/metrics/biobert` | GET | BioBERT training metrics |
| `/api/metrics/baseline` | GET | Baseline training metrics |
| `/api/metrics/compare` | GET | Side-by-side metrics |

## Example Request

```bash
curl -X POST http://localhost:8000/api/predict/biobert \
  -H "Content-Type: application/json" \
  -d '{
    "gene": "BRCA1",
    "variation": "V600E",
    "clinical_text": "This mutation has been associated with increased sensitivity to targeted therapy in melanoma patients."
  }'
```

## Project Structure

```
backend/
├── app/
│   ├── main.py              # App entrypoint, lifespan, middleware
│   ├── config.py             # Pydantic settings
│   ├── schemas.py            # Request/response models
│   ├── routers/
│   │   ├── predict.py        # /api/predict endpoints
│   │   ├── metrics.py        # /api/metrics endpoints
│   │   └── health.py         # /api/health endpoint
│   └── services/
│       ├── biobert_service.py  # BioBERT V3 inference
│       ├── baseline_service.py # Logistic Regression inference
│       └── preprocessing.py   # Text cleaning & formatting
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.10+
- Trained model artefacts (from the training pipeline):
  - `biobert_outputs_v3/best_model.pt`
  - `biobert_outputs_v3/tokenizer/`
  - `biobert_outputs_v3/label_encoder.pkl`
  - `Models/baseline_logreg.pkl`
  - `processed data/tfidf.pkl`
  - `processed data/label_encoder.pkl`
