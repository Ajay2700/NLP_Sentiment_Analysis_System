from __future__ import annotations

import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Dense, Dropout, Embedding
from tensorflow.keras.models import Sequential

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, save_json
else:
    from .text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the LSTM sentiment model.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--lstm-units", type=int, default=64)
    return parser.parse_args()


def build_model(vocab_size: int, sequence_length: int, embedding_dim: int, lstm_units: int) -> Sequential:
    model = Sequential(
        [
            Embedding(vocab_size, embedding_dim),
            LSTM(lstm_units),
            Dropout(0.3),
            Dense(32, activation="relu"),
            Dense(2, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("LSTM Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("LSTM Accuracy Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_plot.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    features = np.load(PROCESSED_DATA_DIR / "dl_features.npz")
    feature_metadata = json.loads(
        (PROCESSED_DATA_DIR / "feature_metadata.json").read_text(encoding="utf-8")
    )

    X_train = features["X_train"]
    X_test = features["X_test"]
    y_train = features["y_train"]
    y_test = features["y_test"]

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train,
    )

    model = build_model(
        vocab_size=feature_metadata["vocab_size"],
        sequence_length=feature_metadata["sequence_length"],
        embedding_dim=args.embedding_dim,
        lstm_units=args.lstm_units,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        ModelCheckpoint(
            filepath=str(MODELS_DIR / "lstm_sentiment.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train_split,
        y_train_split,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "model": "LSTM",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "epochs_trained": len(history.history["loss"]),
    }

    plot_history(history)
    save_json(metrics, RESULTS_DIR / "dl_metrics.json")
    print(f"Saved DL metrics to: {RESULTS_DIR / 'dl_metrics.json'}")


if __name__ == "__main__":
    main()
