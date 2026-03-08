from __future__ import annotations

import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

import joblib
import pandas as pd
import seaborn as sns
import sys
from matplotlib import pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, label_to_name
else:
    from .text_utils import MODELS_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, label_to_name


def evaluate_model(model_name: str, model, X_train, y_train, X_test, y_test) -> dict:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0),
    }
    return metrics


def plot_accuracy_comparison(metrics_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    sns.barplot(data=metrics_df, x="model", y="accuracy", hue="model", palette="mako", legend=False)
    plt.title("Classical Model Accuracy Comparison")
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_plot.png", dpi=200)
    plt.close()


def plot_confusion_matrix(best_model_name: str, model, X_test, y_test) -> None:
    predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[label_to_name(0), label_to_name(1)],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix: {best_model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()


def main() -> None:
    artifacts = joblib.load(PROCESSED_DATA_DIR / "ml_features.joblib")
    X_train = artifacts["X_train"]
    X_test = artifacts["X_test"]
    y_train = artifacts["y_train"]
    y_test = artifacts["y_test"]

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=None),
        "Support Vector Machine": SVC(kernel="linear", probability=True, random_state=42),
    }

    results = []
    fitted_models = {}

    for model_name, model in models.items():
        metrics = evaluate_model(model_name, model, X_train, y_train, X_test, y_test)
        results.append(metrics)
        fitted_models[model_name] = model

    metrics_df = pd.DataFrame(results).sort_values(by="f1_score", ascending=False)
    metrics_df.to_csv(RESULTS_DIR / "ml_model_metrics.csv", index=False)

    model_paths = {
        "Naive Bayes": MODELS_DIR / "naive_bayes.joblib",
        "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
        "Support Vector Machine": MODELS_DIR / "svm.joblib",
    }
    for model_name, model in fitted_models.items():
        joblib.dump(model, model_paths[model_name])

    best_model_name = metrics_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]

    plot_accuracy_comparison(metrics_df)
    plot_confusion_matrix(best_model_name, best_model, X_test, y_test)

    summary_path = RESULTS_DIR / "ml_training_summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                f"Best classical model: {best_model_name}",
                f"Accuracy: {metrics_df.iloc[0]['accuracy']:.4f}",
                f"Precision: {metrics_df.iloc[0]['precision']:.4f}",
                f"Recall: {metrics_df.iloc[0]['recall']:.4f}",
                f"F1 Score: {metrics_df.iloc[0]['f1_score']:.4f}",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Saved ML metrics to: {RESULTS_DIR / 'ml_model_metrics.csv'}")


if __name__ == "__main__":
    main()
