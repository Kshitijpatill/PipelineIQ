import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schema import BuildCommit, PredictionResult
from src.preprocess import preprocess_data

BASE_DIR = Path(__file__).parent.parent
app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    models_dir = BASE_DIR / "models"
    model_path = models_dir / "best_model.pkl"
    scaler_path = models_dir / "scaler.pkl"
    feature_names_path = models_dir / "feature_names.pkl"
    meta_path = models_dir / "model_meta.json"

    if not model_path.exists() or not scaler_path.exists() or not feature_names_path.exists():
        raise RuntimeError("Models not found. Run: python src/train.py")

    app_state["model"] = joblib.load(model_path)
    app_state["scaler"] = joblib.load(scaler_path)
    app_state["feature_names"] = joblib.load(feature_names_path)
    app_state["model_meta"] = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    yield
    app_state.clear()


app = FastAPI(
    title="PipelineIQ - Pre-Build CI/CD Failure Prediction API (Phase 1)",
    description="Strict pre-commit risk scoring with cost-aware CI pipeline gating.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "service": "PipelineIQ Core Inference Engine",
        "phase": "Phase 1 - Pre-Build Isolation & Cost-Aware Gating",
        "docs_url": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in app_state}


@app.get("/model-info")
def model_info():
    return app_state.get("model_meta", {})


@app.post("/predict", response_model=PredictionResult)
def predict(commit: BuildCommit):
    df = pd.DataFrame([commit.model_dump()])
    X_input, _, _ = preprocess_data(df, fit_scaler=False, scaler=app_state["scaler"])
    X_input = X_input.reindex(columns=app_state["feature_names"], fill_value=0)

    model = app_state["model"]
    fail_probability = float(model.predict_proba(X_input)[0][1])
    threshold = float(app_state.get("model_meta", {}).get("decision_threshold", 0.5))
    prediction = "FAIL" if fail_probability >= threshold else "PASS"

    # 3-Tier Cost-Aware Decision Gate (Gap 4)
    if fail_probability < 0.30:
        risk_level = "LOW"
        recommended_action = "FAST_TRACK: Run lightweight build / skip redundant checks"
    elif fail_probability < 0.70:
        risk_level = "MEDIUM"
        recommended_action = "STANDARD_RUN: Execute full CI test suite"
    else:
        risk_level = "HIGH"
        recommended_action = "BLOCK_AND_ALERT: Flag PR and require developer verification"

    return PredictionResult(
        prediction=prediction,
        failure_probability=round(fail_probability, 4),
        risk_level=risk_level,
        recommended_action=recommended_action,
    )
