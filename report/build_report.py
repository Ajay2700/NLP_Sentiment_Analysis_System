"""
Generate a professional project report PDF.
Run: python report/build_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPORT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPORT_DIR.parent / "results"
OUTPUT_PATH = REPORT_DIR / "project_report.pdf"


def load_metrics() -> dict:
    """Load model metrics from results."""
    metrics = {}
    try:
        with open(RESULTS_DIR / "model_comparison.csv") as f:
            lines = f.readlines()
        if len(lines) > 1:
            headers = lines[0].strip().split(",")
            for line in lines[1:]:
                parts = line.strip().split(",")
                if len(parts) >= 5:
                    name = parts[0]
                    metrics[name] = {
                        "accuracy": float(parts[1]) * 100 if parts[1] else 0,
                        "precision": float(parts[2]) * 100 if parts[2] else 0,
                        "recall": float(parts[3]) * 100 if parts[3] else 0,
                        "f1_score": float(parts[4]) * 100 if parts[4] else 0,
                    }
    except Exception:
        pass
    return metrics


def build_report() -> None:
    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        name="CustomTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=12,
        textColor=colors.HexColor("#1e3a5f"),
    )
    heading_style = ParagraphStyle(
        name="CustomHeading",
        parent=styles["Heading2"],
        fontSize=12,
        spaceBefore=14,
        spaceAfter=6,
        textColor=colors.HexColor("#2c5282"),
    )
    body_style = ParagraphStyle(
        name="CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=6,
        leading=14,
    )

    story = []

    # Title
    story.append(Paragraph("Explainable NLP Sentiment Analysis System for Social Media", title_style))
    story.append(Paragraph(
        "<i>Industry-Grade Capstone Project — Machine Learning & Deep Learning Comparison</i>",
        body_style,
    ))
    story.append(Spacer(1, 0.3 * inch))

    # 1. Problem Statement
    story.append(Paragraph("1. Problem Statement", heading_style))
    story.append(Paragraph(
        "Organizations increasingly rely on social media and user-generated text to understand public "
        "opinion, monitor brand health, and respond to customer feedback. Manual review does not scale. "
        "This project builds an automated sentiment analysis system that classifies text as positive or "
        "negative and provides local, interpretable explanations for each prediction using LIME.",
        body_style,
    ))

    # 2. Dataset Description
    story.append(Paragraph("2. Dataset Description", heading_style))
    story.append(Paragraph(
        "The project uses the public <b>IMDB Movie Reviews</b> dataset from Hugging Face. It contains "
        "50,000 labeled reviews split evenly across positive and negative sentiment. Although the domain "
        "is movie reviews, the preprocessing and model architecture generalize to product reviews, tweets, "
        "and other social media text.",
        body_style,
    ))

    # 3. Methodology
    story.append(Paragraph("3. Methodology", heading_style))
    story.append(Paragraph(
        "<b>Preprocessing:</b> Lowercasing, URL removal, punctuation removal, stopword filtering (NLTK), "
        "tokenization, and lemmatization (spaCy).",
        body_style,
    ))
    story.append(Paragraph(
        "<b>Feature Engineering:</b> Two parallel pipelines — (1) TF-IDF vectors (25K features, bigrams) "
        "for classical ML; (2) Keras tokenization and padded sequences (max length 200) for the LSTM.",
        body_style,
    ))
    story.append(Paragraph(
        "<b>Models:</b> Multinomial Naive Bayes, Logistic Regression, linear SVM, and an LSTM (Embedding → "
        "LSTM → Dropout → Dense softmax). All models are evaluated on accuracy, precision, recall, and F1. "
        "The best model is registered for deployment.",
        body_style,
    ))

    # 4. Results
    story.append(Paragraph("4. Results", heading_style))
    metrics = load_metrics()
    if metrics:
        data = [["Model", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)"]]
        for name, m in metrics.items():
            data.append([
                name,
                f"{m.get('accuracy', 0):.2f}",
                f"{m.get('precision', 0):.2f}",
                f"{m.get('recall', 0):.2f}",
                f"{m.get('f1_score', 0):.2f}",
            ])
        t = Table(data)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.15 * inch))
        best = max(metrics.items(), key=lambda x: x[1].get("f1_score", 0))
        story.append(Paragraph(
            f"<b>Best Model:</b> {best[0]} with F1 = {best[1].get('f1_score', 0):.2f}%",
            body_style,
        ))
    else:
        story.append(Paragraph("Run the training pipeline to generate metrics.", body_style))

    # 5. Explainability
    story.append(Paragraph("5. Explainability", heading_style))
    story.append(Paragraph(
        "LIME (Local Interpretable Model-agnostic Explanations) is used to highlight which tokens most "
        "strongly support positive or negative predictions. The Streamlit app displays these weights "
        "alongside each prediction, improving trust and supporting stakeholder communication.",
        body_style,
    ))

    # 6. Visualizations
    story.append(Paragraph("6. Visualizations", heading_style))
    story.append(Paragraph(
        "The pipeline generates: word frequency plots, confusion matrices, model accuracy comparison, "
        "LSTM training/validation loss curves, and LIME explanation charts. All outputs are saved in "
        "<code>results/</code> and can be used for reports or presentations.",
        body_style,
    ))

    # 7. Limitations
    story.append(Paragraph("7. Limitations", heading_style))
    story.append(Paragraph(
        "The system focuses on English-language binary sentiment. LSTM performance is sensitive to "
        "training size and compute; with limited CPU training it may underperform classical models. "
        "Domain shift (e.g., from reviews to tweets) may require retraining or fine-tuning.",
        body_style,
    ))

    # 8. Future Improvements
    story.append(Paragraph("8. Future Improvements", heading_style))
    story.append(Paragraph(
        "• Multi-class sentiment (positive / neutral / negative)<br/>"
        "• Transformer-based models (BERT, RoBERTa)<br/>"
        "• Domain adaptation to Twitter/social media<br/>"
        "• Active learning for annotation efficiency<br/>"
        "• Model drift monitoring and retraining pipelines<br/>"
        "• Containerized deployment (Docker, Kubernetes)",
        body_style,
    ))

    doc.build(story)
    print(f"Report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_report()
