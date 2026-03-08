from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import pickle

from tabulate import tabulate
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, CLASS_NAMES, preprocess_text
else:
    from .text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, CLASS_NAMES, preprocess_text


MODEL_PATHS = {
    "Naive Bayes": MODELS_DIR / "naive_bayes.joblib",
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Support Vector Machine": MODELS_DIR / "svm.joblib",
    "LSTM": MODELS_DIR / "lstm_sentiment.keras",
}


def build_registry(best_row: pd.Series) -> dict:
    registry = {
        "status": "ready",
        "best_model_name": best_row["model"],
        "class_names": CLASS_NAMES,
    }

    if best_row["model"] == "LSTM":
        feature_metadata = json.loads(
            (PROCESSED_DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8")
        )
        registry.update(
            {
                "model_type": "dl",
                "model_path": str(MODEL_PATHS["LSTM"]),
                "tokenizer_path": str(MODELS_DIR / "keras_tokenizer.joblib"),
                "max_len": int(feature_metadata["sequence_length"]),
            }
        )
        return registry

    registry.update(
        {
            "model_type": "ml",
            "model_path": str(MODEL_PATHS[best_row["model"]]),
            "vectorizer_path": str(MODELS_DIR / "tfidf_vectorizer.joblib"),
        }
    )
    return registry


def create_prediction_examples(best_registry: dict) -> None:
    sample_texts = [
        "I absolutely loved this movie and the ending was brilliant.",
        "The plot was boring and the acting felt terrible.",
        "The film was okay, but nothing really stood out.",
    ]
    class_names = best_registry.get("class_names", CLASS_NAMES)

    if best_registry["model_type"] == "ml":
        model = joblib.load(best_registry["model_path"])
        vectorizer = joblib.load(best_registry["vectorizer_path"])
        features = vectorizer.transform([preprocess_text(text) for text in sample_texts])
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(features)
        else:
            scores = model.decision_function(features)
            if scores.ndim == 1:
                scores = np.vstack([-scores, scores]).T
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probabilities = exp_s / exp_s.sum(axis=1, keepdims=True)
    else:
        tokenizer = joblib.load(best_registry["tokenizer_path"])
        model = load_model(best_registry["model_path"])
        sequences = tokenizer.texts_to_sequences([preprocess_text(text) for text in sample_texts])
        padded = pad_sequences(
            sequences,
            maxlen=best_registry["max_len"],
            padding="post",
            truncating="post",
        )
        probabilities = model.predict(padded, verbose=0)

    labels = [class_names[int(np.argmax(row))] for row in probabilities]
    confidences = [float(np.max(row)) for row in probabilities]
    examples = pd.DataFrame(
        {
            "text": sample_texts,
            "predicted_label": labels,
            "confidence": confidences,
        }
    )
    examples.to_csv(RESULTS_DIR / "prediction_examples.csv", index=False)

    fig, axis = plt.subplots(figsize=(12, 3))
    axis.axis("off")
    table = axis.table(
        cellText=examples.round({"confidence": 3}).values,
        colLabels=examples.columns,
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "prediction_examples.png", dpi=200, bbox_inches="tight")
    plt.close()


def main() -> None:
    ml_path = RESULTS_DIR / "ml_model_metrics.csv"
    dl_path = RESULTS_DIR / "dl_metrics.json"
    if not ml_path.exists():
        raise FileNotFoundError(f"ML metrics not found at {ml_path}. Run train_ml_models.py first.")
    if not dl_path.exists():
        raise FileNotFoundError(f"DL metrics not found at {dl_path}. Run train_dl_model.py first.")

    ml_metrics = pd.read_csv(ml_path)
    dl_metrics = pd.DataFrame([json.loads(dl_path.read_text(encoding="utf-8"))])

    comparison = pd.concat([ml_metrics, dl_metrics], ignore_index=True)
    comparison = comparison.sort_values(by=["f1_score", "accuracy"], ascending=False).reset_index(drop=True)
    comparison["is_best_model"] = False
    comparison.loc[0, "is_best_model"] = True

    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    (RESULTS_DIR / "model_comparison.md").write_text(
        tabulate(comparison, headers="keys", tablefmt="pipe", showindex=False),
        encoding="utf-8",
    )

    best_registry = build_registry(comparison.iloc[0])
    with (MODELS_DIR / "saved_models.pkl").open("wb") as file_pointer:
        pickle.dump(best_registry, file_pointer)

    create_prediction_examples(best_registry)
    print(f"Best model: {best_registry['best_model_name']}")


if __name__ == "__main__":
    main()
