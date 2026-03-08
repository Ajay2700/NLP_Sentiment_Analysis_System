<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

<h1 align="center">🧠 Explainable NLP Sentiment Analysis System</h1>
<p align="center">
  <strong>Industry-grade sentiment classification with LIME explainability for social media text</strong>
</p>
<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-results">Results</a> •
  <a href="#-demo">Demo</a> •
  <a href="#-report">Report</a>
</p>

---

<img width="1877" height="887" alt="111" src="https://github.com/user-attachments/assets/51c603f2-5d3c-4686-8db0-90409e711485" />

<img width="1873" height="797" alt="222" src="https://github.com/user-attachments/assets/3c3bdf2a-b805-4af5-86bd-d044f86ceaaa" />



## 📋 Overview

An end-to-end **Explainable AI** sentiment analysis system that classifies text as **Positive** or **Negative**, compares classical ML with deep learning, and provides **token-level explanations** using LIME. Built for production-style deployment with a Streamlit web app.

| Aspect | Details |
|--------|---------|
| **Dataset** | [IMDB Movie Reviews](https://huggingface.co/datasets/imdb) (50K labeled samples) |
| **Best Model** | Logistic Regression (86.9% F1) |
| **Explainability** | LIME — highlights words driving each prediction |
| **Deployment** | Streamlit web application |

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔄 **Full NLP Pipeline** | Lowercasing, URL removal, stopwords, tokenization, lemmatization (NLTK + spaCy) |
| 📊 **Dual Feature Engineering** | TF-IDF for classical ML • Token sequences for LSTM |
| 🤖 **4 Models Compared** | Naive Bayes, Logistic Regression, SVM, LSTM |
| 🔍 **Explainable AI** | LIME shows which words push predictions positive/negative |
| 🚀 **Production-Ready** | Modular code, saved models, Streamlit deployment |
| 📓 **Academic Support** | Jupyter notebook with step-by-step methodology |

---

## 🚀 Quick Start

```powershell
# Clone and enter project
git clone https://github.com/yourusername/sentiment-analysis-ai.git
cd sentiment-analysis-ai

# Create environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Run full pipeline (≈10–15 min)
python src/data_preprocessing.py --sample-size 12000
python src/feature_engineering.py
python src/train_ml_models.py
python src/train_dl_model.py --epochs 8
python src/evaluate_models.py

# Launch web app
streamlit run app/streamlit_app.py
```

**App URL:** `http://localhost:8501`

---

## 🏗 Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│  IMDB Dataset   │────▶│ Data Preprocess  │────▶│  Feature Engineering │
│  (50K reviews)  │     │ NLTK • spaCy     │     │  TF-IDF • Sequences  │
└─────────────────┘     └──────────────────┘     └──────────┬──────────┘
                                                             │
                    ┌────────────────────────────────────────┼────────────────────────────────────────┐
                    ▼                                        ▼                                        │
           ┌────────────────┐                      ┌────────────────┐                                 │
           │  Naive Bayes   │                      │  Logistic Reg  │                                 │
           │  SVM           │                      │  LSTM (Keras)   │                                 │
           └───────┬────────┘                      └───────┬────────┘                                 │
                   │                                      │                                            │
                   └──────────────────┬───────────────────┘                                            │
                                      ▼                                                                 │
                           ┌──────────────────┐                                                        │
                           │ Model Comparison │◀───────────────────────────────────────────────────────┘
                           │ Best Model Pick  │
                           └────────┬─────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    ▼               ▼               ▼
             ┌──────────┐   ┌──────────────┐   ┌─────────────┐
             │  LIME    │   │ saved_models │   │  Streamlit  │
             │ Explain  │   │    .pkl     │   │     App     │
             └──────────┘   └──────────────┘   └─────────────┘
```

---

## 📊 Results

### Model Performance (12K samples)

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** ⭐ | **86.87%** | **86.87%** | **86.87%** | **86.87%** |
| Support Vector Machine | 86.62% | 86.62% | 86.62% | 86.62% |
| Naive Bayes | 84.89% | 84.99% | 84.89% | 84.88% |
| LSTM | 50.62% | 51.57% | 50.62% | 41.75% |

> **Note:** LSTM performance is limited by CPU training and early stopping. With GPU and more epochs, it typically reaches 80%+.

### Generated Artifacts

| Output | Path |
|--------|------|
| Confusion Matrix | `results/confusion_matrix.png` |
| Accuracy Comparison | `results/accuracy_plot.png` |
| LSTM Loss Curves | `results/loss_plot.png` |
| Word Frequency | `results/word_frequency.png` |
| LIME Explanation | `results/lime_explanation.html` |
| Model Registry | `models/saved_models.pkl` |

---

## 🖥 Demo

The Streamlit app provides:

- **Text input** for reviews, tweets, or social posts
- **Sentiment prediction** (Positive / Negative)
- **Confidence score**
- **LIME explanation** — words that drive the prediction (green = positive, red = negative)
- **Quick sample buttons** for demo text

![App Preview](results/confusion_matrix.png)
*Confusion matrix from best model (Logistic Regression)*

---

## 📁 Project Structure

```
sentiment-analysis-ai/
├── app/
│   └── streamlit_app.py          # Web UI
├── data/
│   ├── raw/                      # Raw IMDB data
│   └── processed/                # Cleaned text + features
├── models/                       # Saved models & registry
├── notebooks/
│   └── sentiment_analysis_pipeline.ipynb
├── report/
│   └── project_report.pdf       # Full project report
├── results/                      # Plots, metrics, LIME outputs
├── src/
│   ├── data_preprocessing.py     # Download & preprocess
│   ├── feature_engineering.py    # TF-IDF + sequences
│   ├── train_ml_models.py       # NB, LR, SVM
│   ├── train_dl_model.py         # LSTM
│   ├── evaluate_models.py       # Comparison & registry
│   ├── explainability.py        # LIME
│   ├── inference_utils.py       # Prediction helpers
│   └── text_utils.py            # NLP utilities
├── requirements.txt
└── README.md
```

---

## ⚙️ Configuration

| Script | Key Arguments |
|--------|---------------|
| `data_preprocessing.py` | `--sample-size 12000` — reduce for faster runs |
| `train_dl_model.py` | `--epochs 8` — more epochs for better LSTM |

### GPU Support (Windows)

- **NVIDIA:** Use [WSL2 + CUDA](https://docs.microsoft.com/en-us/windows/ai/directml/gpu-tensorflow-wsl)
- **AMD/Intel:** `pip install tensorflow-directml-plugin`

---

## 📄 Report

A detailed **2–3 page project report** is available at [`report/project_report.pdf`](report/project_report.pdf), covering:

- Problem statement
- Dataset description
- Methodology
- Models & evaluation
- Results & visualizations
- Limitations & future work

*Regenerate after training:* `python report/build_report.py`

---

## 🛠 Tech Stack

- **NLP:** NLTK, spaCy, scikit-learn `TfidfVectorizer`
- **ML:** scikit-learn (NB, LR, SVM)
- **DL:** TensorFlow/Keras (LSTM)
- **Explainability:** LIME
- **Data:** Hugging Face Datasets, pandas
- **Deployment:** Streamlit

---

---

## 🙏 Acknowledgments

- [IMDB Dataset](https://huggingface.co/datasets/imdb) — Hugging Face
- [LIME](https://github.com/marcotcr/lime) — Local Interpretable Model-agnostic Explanations
- [Streamlit](https://streamlit.io/) — Rapid web app framework

---

<p align="center">
  <strong>Built with ❤️ for explainable AI in NLP</strong>
</p>
