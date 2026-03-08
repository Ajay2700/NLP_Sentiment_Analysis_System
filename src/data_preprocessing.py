from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="pandas")
from pathlib import Path
import sys

import pandas as pd
from datasets import load_dataset

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.text_utils import (
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
        RANDOM_STATE,
        ensure_directories,
        plot_word_frequency,
        preprocess_texts,
        save_json,
    )
else:
    from .text_utils import (
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
        RANDOM_STATE,
        ensure_directories,
        plot_word_frequency,
        preprocess_texts,
        save_json,
    )


DEFAULT_RAW_PATH = RAW_DATA_DIR / "imdb_raw.csv"
DEFAULT_PROCESSED_PATH = PROCESSED_DATA_DIR / "imdb_processed.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and preprocess the IMDB dataset.")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=12000,
        help="Optional total sample size to reduce training time during development.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="imdb",
        help="Hugging Face dataset identifier.",
    )
    return parser.parse_args()


def _sample_dataframe(dataframe: pd.DataFrame, sample_size: int | None) -> pd.DataFrame:
    if not sample_size or sample_size >= len(dataframe):
        return dataframe.copy()

    samples_per_group = max(sample_size // dataframe["label"].nunique(), 1)
    groups = [
        group.sample(n=min(len(group), samples_per_group), random_state=RANDOM_STATE)
        for _, group in dataframe.groupby("label", sort=False)
    ]
    sampled = pd.concat(groups, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def download_dataset(dataset_name: str, sample_size: int | None) -> pd.DataFrame:
    dataset = load_dataset(dataset_name)
    train_frame = dataset["train"].to_pandas()
    test_frame = dataset["test"].to_pandas()

    train_frame["split"] = "train"
    test_frame["split"] = "test"

    combined = pd.concat([train_frame, test_frame], ignore_index=True)
    combined = combined.rename(columns={"text": "raw_text"})
    return _sample_dataframe(combined, sample_size=sample_size)


def preprocess_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    processed = dataframe.copy()
    processed["clean_text"] = preprocess_texts(processed["raw_text"].fillna("").tolist())
    processed["text_length"] = processed["raw_text"].fillna("").str.len()
    processed = processed[processed["clean_text"].str.len() > 0].reset_index(drop=True)
    return processed


def main() -> None:
    args = parse_args()
    ensure_directories()

    raw_df = download_dataset(args.dataset_name, args.sample_size)
    raw_df.to_csv(DEFAULT_RAW_PATH, index=False)

    processed_df = preprocess_dataframe(raw_df)
    processed_df.to_csv(DEFAULT_PROCESSED_PATH, index=False)

    plot_word_frequency(
        processed_df["clean_text"].tolist(),
        Path(__file__).resolve().parents[1] / "results" / "word_frequency.png",
    )

    summary = {
        "dataset_name": args.dataset_name,
        "raw_rows": int(len(raw_df)),
        "processed_rows": int(len(processed_df)),
        "class_distribution": processed_df["label"].value_counts().sort_index().to_dict(),
        "raw_path": str(DEFAULT_RAW_PATH),
        "processed_path": str(DEFAULT_PROCESSED_PATH),
    }
    save_json(summary, PROCESSED_DATA_DIR / "preprocessing_summary.json")
    print(f"Saved raw dataset to: {DEFAULT_RAW_PATH}")
    print(f"Saved processed dataset to: {DEFAULT_PROCESSED_PATH}")


if __name__ == "__main__":
    main()
