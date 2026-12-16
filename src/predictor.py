"""Inference wrapper for the best trained DANA sentiment model."""

from pathlib import Path
import joblib
from src.preprocessing import preprocess_for_svm

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "svm" / "best_classic_pipeline.joblib"


class SentimentPredictor:
    """Loads the trained TF-IDF + classifier pipeline and runs end-to-end inference."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.pipeline = joblib.load(self.model_path)
        self.classes = list(self.pipeline.classes_)

    def predict(self, text: str) -> dict:
        """Preprocess raw review text and return predicted label with class probabilities."""
        processed = preprocess_for_svm(text)
        label = str(self.pipeline.predict([processed])[0])

        probs = {}
        if hasattr(self.pipeline, "predict_proba"):
            raw_probs = self.pipeline.predict_proba([processed])[0]
            probs = {str(cls): float(p) for cls, p in zip(self.classes, raw_probs)}

        return {
            "text": text,
            "preprocessed": processed,
            "sentiment": label,
            "probabilities": probs,
            "confidence": float(max(probs.values())) if probs else None,
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Run sentiment prediction on a list of raw review strings."""
        return [self.predict(t) for t in texts]
