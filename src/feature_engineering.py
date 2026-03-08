from __future__ import annotations

import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.text_utils import PROCESSED_DATA_DIR, MODELS_DIR, save_json
else:
    from .text_utils import PROCESSED_DATA_DIR, MODELS_DIR, save_json


DEFAULT_PROCESSED_PATH = PROCESSED_DATA_DIR / "imdb_processed.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create TF-IDF and sequence features.")
    parser.add_argument("--max-features", type=int, default=25000)
    parser.add_argument("--sequence-length", type=int, default=200)
    parser.add_argument("--vocab-size", type=int, default=20000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = pd.read_csv(DEFAULT_PROCESSED_PATH)

    train_df = dataframe[dataframe["split"] == "train"].copy()
    test_df = dataframe[dataframe["split"] == "test"].copy()

    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(train_df["clean_text"])
    X_test_tfidf = vectorizer.transform(test_df["clean_text"])

    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(
        {
            "X_train": X_train_tfidf,
            "X_test": X_test_tfidf,
            "y_train": train_df["label"].to_numpy(),
            "y_test": test_df["label"].to_numpy(),
            "train_texts": train_df["clean_text"].tolist(),
            "test_texts": test_df["clean_text"].tolist(),
        },
        PROCESSED_DATA_DIR / "ml_features.joblib",
    )

    tokenizer = Tokenizer(num_words=args.vocab_size, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_df["clean_text"])
    X_train_seq = tokenizer.texts_to_sequences(train_df["clean_text"])
    X_test_seq = tokenizer.texts_to_sequences(test_df["clean_text"])

    X_train_pad = pad_sequences(
        X_train_seq,
        maxlen=args.sequence_length,
        padding="post",
        truncating="post",
    )
    X_test_pad = pad_sequences(
        X_test_seq,
        maxlen=args.sequence_length,
        padding="post",
        truncating="post",
    )

    np.savez_compressed(
        PROCESSED_DATA_DIR / "dl_features.npz",
        X_train=X_train_pad,
        X_test=X_test_pad,
        y_train=train_df["label"].to_numpy(),
        y_test=test_df["label"].to_numpy(),
    )
    joblib.dump(tokenizer, MODELS_DIR / "keras_tokenizer.joblib")

    save_json(
        {
            "max_features": args.max_features,
            "sequence_length": args.sequence_length,
            "vocab_size": args.vocab_size,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        },
        PROCESSED_DATA_DIR / "feature_metadata.json",
    )

    print(f"Saved TF-IDF artifacts to: {PROCESSED_DATA_DIR / 'ml_features.joblib'}")
    print(f"Saved sequence artifacts to: {PROCESSED_DATA_DIR / 'dl_features.npz'}")


if __name__ == "__main__":
    main()
