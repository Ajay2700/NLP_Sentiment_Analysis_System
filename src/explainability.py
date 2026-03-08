from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_text import LimeTextExplainer

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.inference_utils import load_bundle, predict_proba_texts
    from src.text_utils import CLASS_NAMES, RESULTS_DIR
else:
    from .inference_utils import load_bundle, predict_proba_texts
    from .text_utils import CLASS_NAMES, RESULTS_DIR


def explain_text(text: str, num_features: int = 8) -> pd.DataFrame:
    bundle = load_bundle()
    class_names = bundle["registry"].get("class_names", CLASS_NAMES)
    explainer = LimeTextExplainer(class_names=class_names)
    explanation = explainer.explain_instance(
        text_instance=text,
        classifier_fn=lambda texts: predict_proba_texts(texts, bundle=bundle),
        num_features=num_features,
    )
    weights = pd.DataFrame(explanation.as_list(), columns=["token", "weight"])
    return weights, explanation


def save_explanation_artifacts(text: str, output_prefix: str = "lime_explanation") -> None:
    weights, explanation = explain_text(text)
    weights.to_csv(RESULTS_DIR / f"{output_prefix}.csv", index=False)
    explanation.save_to_file(str(RESULTS_DIR / f"{output_prefix}.html"))

    plt.figure(figsize=(10, 5))
    colors = ["#2ca02c" if weight > 0 else "#d62728" for weight in weights["weight"]]
    plt.barh(weights["token"], weights["weight"], color=colors)
    plt.title("LIME Explanation Weights")
    plt.xlabel("Contribution to Prediction")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"{output_prefix}.png", dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LIME explanations for a text sample.")
    parser.add_argument(
        "--text",
        type=str,
        default="The movie had an emotional ending and outstanding performances.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_explanation_artifacts(args.text)
    print(f"Saved explanation artifacts to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
