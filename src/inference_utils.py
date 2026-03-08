from __future__ import annotations

import os
import pickle

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import sys
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.text_utils import CLASS_NAMES, MODELS_DIR, preprocess_text


def load_registry(registry_path: Path | None = None) -> dict:
    registry_path = registry_path or MODELS_DIR / "saved_models.pkl"
    if not registry_path.exists():
        raise FileNotFoundError(f"Model registry not found at {registry_path}. Run the training pipeline first.")
    with registry_path.open("rb") as file_pointer:
        return pickle.load(file_pointer)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def load_bundle(registry: dict | None = None) -> dict:
    registry = registry or load_registry()
    model_type = registry.get("model_type")

    if registry.get("status") != "ready":
        raise RuntimeError(
            "No trained model bundle is available yet. Run the training pipeline first."
        )

    if model_type == "ml":
        return {
            "registry": registry,
            "model": joblib.load(Path(registry["model_path"])),
            "vectorizer": joblib.load(Path(registry["vectorizer_path"])),
        }

    if model_type == "dl":
        return {
            "registry": registry,
            "model": load_model(Path(registry["model_path"])),
            "tokenizer": joblib.load(Path(registry["tokenizer_path"])),
            "max_len": int(registry["max_len"]),
        }

    raise ValueError(f"Unsupported model type: {model_type}")


def predict_proba_texts(texts: Iterable[str], bundle: dict | None = None) -> np.ndarray:
    bundle = bundle or load_bundle()
    registry = bundle["registry"]
    processed_texts = [preprocess_text(text) for text in texts]

    if registry["model_type"] == "ml":
        features = bundle["vectorizer"].transform(processed_texts)
        model = bundle["model"]
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)
        else:
            scores = model.decision_function(features)
            if scores.ndim == 1:
                scores = np.vstack([-scores, scores]).T
            probabilities = _softmax(scores)
        return probabilities

    sequences = bundle["tokenizer"].texts_to_sequences(processed_texts)
    padded = pad_sequences(
        sequences,
        maxlen=bundle["max_len"],
        padding="post",
        truncating="post",
    )
    probabilities = bundle["model"].predict(padded, verbose=0)
    return probabilities


def predict_text(text: str, bundle: dict | None = None) -> dict:
    bundle = bundle or load_bundle()
    probabilities = predict_proba_texts([text], bundle=bundle)[0]
    label_index = int(np.argmax(probabilities))
    class_names = bundle["registry"].get("class_names", CLASS_NAMES)
    return {
        "label_index": label_index,
        "label_name": class_names[label_index],
        "confidence": float(probabilities[label_index]),
        "probabilities": probabilities.tolist(),
    }
