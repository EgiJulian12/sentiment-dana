import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "svm" / "best_classic_pipeline.joblib"
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

LABEL_MAP = {
    0: "Negatif",
    1: "Netral",
    2: "Positif",
    -1: "Negatif",
    "negative": "Negatif",
    "neutral": "Netral",
    "positive": "Positif",
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif",
}

app = FastAPI(title="Analisis Sentimen DANA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=500, detail=f"Model tidak ditemukan: {MODEL_PATH}")
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def normalize_label(pred):
    if isinstance(pred, str):
        return LABEL_MAP.get(pred.strip().lower(), pred)
    return LABEL_MAP.get(pred, str(pred))


class ReviewRequest(BaseModel):
    text: str


@app.get("/api/health")
def health():
    return {"status": "ok", "model_exists": MODEL_PATH.exists()}


@app.post("/api/predict")
def predict_sentiment(payload: ReviewRequest):
    teks = payload.text.strip()
    if not teks:
        raise HTTPException(status_code=400, detail="Teks ulasan tidak boleh kosong.")

    pipeline = get_pipeline()
    pred = pipeline.predict([teks])[0]
    label = normalize_label(pred)

    probabilities = []
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([teks])[0]
        for cls, prob in zip(pipeline.classes_, probs):
            probabilities.append({
                "label": normalize_label(cls),
                "probability": round(float(prob) * 100, 2),
            })

    return {"text": teks, "sentiment": label, "probabilities": probabilities}


@app.get("/api/metrics")
def get_metrics():
    data = {}
    for fname in ["final_model_comparison.csv", "classic_model_comparison.csv", "indobert_metrics.csv"]:
        fpath = METRICS_DIR / fname
        if fpath.exists() and fpath.stat().st_size > 0:
            data[fname] = pd.read_csv(fpath).fillna("").to_dict(orient="records")

    report_path = METRICS_DIR / "classification_report.json"
    if report_path.exists() and report_path.stat().st_size > 0:
        data["classification_report"] = json.loads(report_path.read_text(encoding="utf-8"))
    return data


@app.get("/api/figures-list")
def list_figures():
    eval_imgs = sorted([f"/outputs/figures/{p.name}" for p in FIGURES_DIR.glob("*.png")]) if FIGURES_DIR.exists() else []
    eda_dir = FIGURES_DIR / "eda"
    eda_imgs = sorted([f"/outputs/figures/eda/{p.name}" for p in eda_dir.glob("*.png")]) if eda_dir.exists() else []
    return {"evaluation": eval_imgs, "eda": eda_imgs}