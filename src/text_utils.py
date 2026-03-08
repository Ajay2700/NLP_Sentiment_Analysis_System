from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")
import re
import string
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import nltk
import pandas as pd
import seaborn as sns
import spacy
from matplotlib import pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORT_DIR = PROJECT_ROOT / "report"

RANDOM_STATE = 42
CLASS_NAMES = ["negative", "positive"]
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_PATTERN = re.compile(r"\s+")
PUNCT_TRANSLATION = str.maketrans("", "", string.punctuation)

_NLP = None


def ensure_directories() -> None:
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, RESULTS_DIR, REPORT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def ensure_nltk_resources() -> None:
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for resource_path, resource_name in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)


def get_spacy_nlp():
    global _NLP
    if _NLP is not None:
        return _NLP

    try:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        _NLP = spacy.blank("en")
    return _NLP


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        text = ""
    text = text.lower()
    text = URL_PATTERN.sub(" ", text)
    text = text.translate(PUNCT_TRANSLATION)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def preprocess_text(text: str, stop_words: set[str] | None = None) -> str:
    ensure_nltk_resources()
    nlp = get_spacy_nlp()
    lemmatizer = WordNetLemmatizer()
    stop_words = stop_words or set(stopwords.words("english"))

    cleaned = normalize_text(text)
    doc = nlp(cleaned)
    processed_tokens: list[str] = []

    for token in doc:
        token_text = token.text.strip()
        if not token_text or not token_text.isalpha() or token_text in stop_words:
            continue

        if token.lemma_ and token.lemma_ != "-PRON-":
            lemma = token.lemma_.lower().strip()
        else:
            lemma = lemmatizer.lemmatize(token_text)

        if lemma and lemma.isalpha() and lemma not in stop_words:
            processed_tokens.append(lemma)

    return " ".join(processed_tokens)


def preprocess_texts(texts: Iterable[str]) -> list[str]:
    ensure_nltk_resources()
    stop_words = set(stopwords.words("english"))
    return [preprocess_text(text, stop_words=stop_words) for text in texts]


def label_to_name(label: int) -> str:
    if label < len(CLASS_NAMES):
        return CLASS_NAMES[label]
    return f"class_{label}"


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_dataframe(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def plot_word_frequency(texts: Sequence[str], output_path: Path, top_n: int = 20) -> None:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(str(text).split())

    if not counter:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    common_words = counter.most_common(top_n)
    words, frequencies = zip(*common_words)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 7))
    sns.barplot(x=list(frequencies), y=list(words), hue=list(words), palette="viridis", legend=False)
    plt.title("Top Processed Word Frequencies")
    plt.xlabel("Frequency")
    plt.ylabel("Word")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
