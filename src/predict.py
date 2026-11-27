"""Model loading and prediction."""
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

from src.preprocessing import clean_text, prepare_text_dataframe

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_model.pkl"

LIMITATIONS = (
    "Predictions come from a statistical text classifier trained on the dataset named in the model "
    "metadata. It can misread sarcasm, mixed opinions, slang and topics unlike its training data. "
    "Treat results as decision support, not ground truth.")


class ModelLoadError(RuntimeError):
    """Raised when the trained model is missing or unusable."""


def load_model(path=MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(f"Model file not found: {path}. Train it first with: python -m src.train")
    try:
        bundle = joblib.load(path)
    except Exception as exc:  # corrupt / incompatible pickle
        raise ModelLoadError(f"Could not load model ({type(exc).__name__}: {exc}). Retrain with: python -m src.train")
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ModelLoadError("Model file has an unexpected format. Retrain with: python -m src.train")
    return bundle


def predict_sentiment(text, bundle: dict) -> dict:
    """Predict one review. Confidence is returned only if the model supports probabilities."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some feedback text.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("The text contains no usable words (only symbols, numbers or stop words).")
    pipe = bundle["pipeline"]
    label = pipe.predict([cleaned])[0]
    result = {"sentiment": str(label), "confidence": None, "probabilities": None,
              "model_name": bundle.get("model_name"), "limitations": LIMITATIONS}
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([cleaned])[0]
        result["probabilities"] = {str(c): float(p) for c, p in zip(pipe.classes_, probs)}
        result["confidence"] = float(max(probs))
    return result


def predict_dataframe(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Predict every review in a DataFrame (validates and cleans first)."""
    data = prepare_text_dataframe(df)
    pipe = bundle["pipeline"]
    data["predicted_sentiment"] = pipe.predict(data["clean_text"])
    if hasattr(pipe, "predict_proba"):
        data["confidence"] = pipe.predict_proba(data["clean_text"]).max(axis=1).round(4)
    return data
