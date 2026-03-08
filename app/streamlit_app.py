from __future__ import annotations

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.explainability import explain_text
from src.inference_utils import load_bundle, predict_text


st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme CSS – sidebar and main area match
st.markdown("""
<style>
    /* Root dark background */
    .stApp { background-color: #0e1117; }
    
    /* Main container */
    .main .block-container { 
        padding-top: 2rem; 
        padding-bottom: 3rem; 
        max-width: 1100px;
        background-color: #0e1117;
    }
    
    /* Header styling */
    h1, h2, h3 { 
        font-weight: 700; 
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
        color: #fafafa !important;
    }
    .stCaption { color: #94a3b8 !important; font-size: 1rem; margin-bottom: 1.5rem; }
    
    /* Labels */
    label { color: #e2e8f0 !important; }
    
    /* Sentiment badge – dark-friendly */
    .sentiment-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.75rem 1.25rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.25rem;
        margin: 0.5rem 0;
    }
    .sentiment-positive { background: linear-gradient(135deg, #14532d 0%, #166534 100%); color: #86efac !important; }
    .sentiment-negative { background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%); color: #fecaca !important; }
    
    /* Metric cards */
    div[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; color: #fafafa !important; }
    div[data-testid="stMetricLabel"] { color: #94a3b8 !important; }
    
    /* Sidebar – dark to match main */
    [data-testid="stSidebar"] { 
        background: linear-gradient(180deg, #0e1117 0%, #1e1e1e 100%) !important;
    }
    [data-testid="stSidebar"] .stMarkdown { font-size: 0.9rem; color: #e2e8f0 !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #fafafa !important; }
    
    /* Sidebar buttons – dark style */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #262626 !important;
        color: #fafafa !important;
        border: 1px solid #404040 !important;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #404040 !important;
        border-color: #525252 !important;
    }
    
    /* Main area buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(0,0,0,0.3); }
    
    /* Text area */
    .stTextArea textarea { background-color: #1e1e1e !important; color: #fafafa !important; }
    
    /* Expanders, dataframes */
    [data-testid="stExpander"] { background-color: #1e1e1e !important; }
    [data-testid="stDataFrame"] { background-color: #1e1e1e !important; }
    
    /* Divider */
    hr { margin: 1.5rem 0; border: none; border-top: 1px solid #334155; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model_bundle():
    return load_bundle()


SAMPLE_TEXTS = [
    ("😊 Positive", "I absolutely loved this movie! The acting was brilliant and the storyline kept me hooked until the very end."),
    ("😞 Negative", "Terrible experience. The plot was boring, the acting felt forced, and I wasted two hours of my life."),
    ("😐 Mixed", "The cinematography was stunning, but the pacing felt too slow. Overall it was okay."),
    ("📱 Social", "Just tried the new coffee shop downtown — best latte I've had in years! Highly recommend."),
]


def render_sentiment_badge(label_name: str, confidence: float) -> None:
    is_positive = label_name.lower() == "positive"
    css_class = "sentiment-positive" if is_positive else "sentiment-negative"
    emoji = "😊" if is_positive else "😞"
    st.markdown(
        f'<div class="sentiment-badge {css_class}">{emoji} {label_name.title()} ({confidence:.0%} confidence)</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    # Sidebar
    with st.sidebar:
        st.markdown("### About")
        st.markdown(
            "This app uses an **explainable NLP** pipeline to classify sentiment and highlight which words drive the prediction."
        )
        st.markdown("---")
        st.markdown("### Quick samples")
        st.markdown("Click to try example text:")
        for label, text in SAMPLE_TEXTS:
            if st.button(label, key=f"sample_{label}", use_container_width=True):
                st.session_state["sample_text"] = text
                st.rerun()
        st.markdown("---")
        try:
            bundle = get_model_bundle()
            model_name = bundle["registry"].get("best_model_name", "Unknown")
            st.markdown(f"**Active model:** {model_name}")
        except Exception:
            st.markdown("**Active model:** _Not loaded_")

    # Main content
    st.title("AI Sentiment Analyzer")
    st.caption("Explainable NLP sentiment analysis for social media–style text")

    # Text input with session state for sample prefill
    default_text = st.session_state.get("sample_text", "")

    text_input = st.text_area(
        "Enter text for sentiment analysis",
        value=default_text,
        placeholder="Type a review, tweet, or social media post here...",
        height=140,
    )

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        predict_clicked = st.button("🔍 Predict sentiment", type="primary", use_container_width=True)

    if predict_clicked:
        if not text_input.strip():
            st.warning("Please enter some text before running inference.")
            return

        with st.spinner("Analyzing sentiment and generating explanation..."):
            try:
                bundle = get_model_bundle()
                prediction = predict_text(text_input, bundle=bundle)
                explanation_df, _ = explain_text(text_input)
            except (FileNotFoundError, RuntimeError) as error:
                st.error(
                    "A trained model bundle is not available yet. Run the training pipeline first."
                )
            except Exception as error:
                st.error(f"An error occurred: {error}")
                return

        st.markdown("---")
        st.subheader("Prediction")

        col_a, col_b = st.columns([2, 1])
        with col_a:
            render_sentiment_badge(prediction["label_name"], prediction["confidence"])
        with col_b:
            st.metric("Confidence", f"{prediction['confidence']:.1%}")

        # Probability distribution
        with st.expander("View probability distribution", expanded=True):
            prob_df = pd.DataFrame({
                "Sentiment": [c.title() for c in bundle["registry"]["class_names"]],
                "Probability": prediction["probabilities"],
            })
            st.bar_chart(prob_df.set_index("Sentiment"), use_container_width=True)

        st.markdown("---")
        st.subheader("Explanation")
        st.caption("Words that most influence the prediction (green = supports positive, red = supports negative)")

        # LIME explanation
        exp_col1, exp_col2 = st.columns([2, 1])
        with exp_col1:
            exp_display = explanation_df.copy()
            exp_display["weight"] = exp_display["weight"].round(3)
            st.dataframe(exp_display[["token", "weight"]], use_container_width=True, hide_index=True)
        with exp_col2:
            st.bar_chart(explanation_df.set_index("token"), use_container_width=True)


if __name__ == "__main__":
    main()
