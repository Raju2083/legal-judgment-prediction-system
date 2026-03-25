# ============================================================
# Legal Judgment Prediction System
# Module: frontend/app.py
# Purpose: Streamlit UI — users paste a case description,
#          click Analyse, and see prediction + similar cases
#          + AI-generated legal reasoning.
# ============================================================

"""
Streamlit Frontend

Run with:
    streamlit run frontend/app.py
"""

import sys
import time
import json
from pathlib import Path
from typing import Optional

import streamlit as st
import httpx
import plotly.graph_objects as go
import plotly.express as px

# ── Page config (must be first Streamlit call) ────────────────
st.set_page_config(
    page_title="LexAI — Legal Judgment Predictor",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Direct-mode imports (when Streamlit runs from repo root) ──
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
API_BASE = "http://localhost:8000"   # FastAPI server


# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@300;400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.4rem;
        color: #1a2a4a;
        margin-bottom: 0;
    }
    .subtitle {
        color: #6b7a99;
        font-size: 0.95rem;
        margin-top: 0.2rem;
        letter-spacing: 0.04em;
    }
    .verdict-box {
        padding: 1.2rem 1.8rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .verdict-guilty {
        background: linear-gradient(135deg, #ffeaea, #ffd0d0);
        border-left: 5px solid #c0392b;
    }
    .verdict-not-guilty {
        background: linear-gradient(135deg, #eafaf1, #d0f5e2);
        border-left: 5px solid #27ae60;
    }
    .verdict-label {
        font-family: 'Playfair Display', serif;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .case-card {
        background: #f8f9ff;
        border: 1px solid #e0e7ff;
        border-left: 4px solid #4a6cf7;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .case-card-title {
        font-weight: 600;
        color: #2d3561;
        font-size: 0.9rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .badge-guilty    { background:#fde8e8; color:#c0392b; }
    .badge-notguilty { background:#e8fdf1; color:#27ae60; }
    .reasoning-box {
        background: #f9fafe;
        border: 1px solid #d8e0ff;
        border-radius: 10px;
        padding: 1.4rem 1.8rem;
        font-size: 0.92rem;
        line-height: 1.8;
        color: #2c3e50;
    }
    div[data-testid="stExpander"] { border: 1px solid #e0e7ff; border-radius: 8px; }
    .stTextArea textarea { font-family: 'Inter', sans-serif; font-size: 0.9rem; }
    .metric-value { font-size: 1.6rem; font-weight: 700; color: #2d3561; }
    .metric-label { font-size: 0.78rem; color: #8899bb; text-transform: uppercase; letter-spacing: 0.06em; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Helper: API call
# ─────────────────────────────────────────────────────────────

def call_predict_api(
    case_text: str,
    top_k: int,
    use_llm: bool,
    timeout: int = 120,
) -> Optional[dict]:
    """POST to /predict and return the JSON response or None on error."""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(
                f"{API_BASE}/predict",
                json={"case_text": case_text, "top_k": top_k, "use_llm": use_llm},
            )
        response.raise_for_status()
        return response.json()
    except httpx.ConnectError:
        st.error(
            "⚠️ Cannot connect to the FastAPI backend at `localhost:8001`.\n\n"
            "Start the mock server first:  \n```\npython -m uvicorn api.main_mock:app --port 8001\n```"
        )
        return None
    except httpx.HTTPStatusError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
        return None
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
        return None


def call_metrics_api() -> Optional[dict]:
    try:
        with httpx.Client(timeout=10) as client:
            r = client.get(f"{API_BASE}/metrics")
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# Plotly helpers
# ─────────────────────────────────────────────────────────────

def make_gauge(value: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value * 100, 1),
        number={"suffix": "%", "font": {"size": 28, "family": "Playfair Display"}},
        title={"text": label, "font": {"size": 13, "color": "#6b7a99"}},
        gauge={
            "axis":  {"range": [0, 100], "tickwidth": 1, "tickcolor": "#aaa"},
            "bar":   {"color": color},
            "steps": [
                {"range": [0,  40], "color": "#f0f4ff"},
                {"range": [40, 70], "color": "#dce7ff"},
                {"range": [70, 100],"color": "#c4d4ff"},
            ],
            "threshold": {
                "line":  {"color": "#2d3561", "width": 3},
                "thickness": 0.75,
                "value": value * 100,
            },
        },
    ))
    fig.update_layout(
        height=200, margin=dict(t=40, b=0, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def make_prob_bar(probabilities: dict) -> go.Figure:
    labels = list(probabilities.keys())
    values = [v * 100 for v in probabilities.values()]
    colors = ["#c0392b" if "guilty" in l and "not" not in l else "#27ae60" for l in labels]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        height=260,
        yaxis=dict(range=[0, 110], title="Probability (%)"),
        xaxis=dict(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=30, l=10, r=10),
        font=dict(family="Inter"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    top_k = st.slider("Similar cases to retrieve", 1, 10, 5)
    use_llm = st.toggle("AI-powered reasoning (LLM)", value=True)
    st.divider()

    st.markdown("## 📊 Model Metrics")
    if st.button("Load metrics"):
        metrics = call_metrics_api()
        if metrics:
            st.metric("Accuracy",   f"{metrics.get('accuracy', 'N/A'):.2%}" if isinstance(metrics.get('accuracy'), float) else "N/A")
            st.metric("F1 (macro)", f"{metrics.get('f1_macro', 'N/A'):.2%}"  if isinstance(metrics.get('f1_macro'), float) else "N/A")
            st.metric("ROC-AUC",    f"{metrics.get('roc_auc', 'N/A'):.2%}"   if isinstance(metrics.get('roc_auc'), float) else "N/A")
            st.metric("CV Accuracy",f"{metrics.get('cv_accuracy_mean','N/A'):.2%}" if isinstance(metrics.get('cv_accuracy_mean'), float) else "N/A")
        else:
            st.warning("Could not load metrics.")

    st.divider()
    st.markdown("## 📖 Example Cases")
    examples = {
        "Drug Possession": (
            "The defendant was arrested for possession of a controlled substance. "
            "Police conducted a lawful search after obtaining a valid warrant. "
            "Laboratory analysis confirmed the substance was methamphetamine "
            "weighing 50 grams. The defendant claimed the substance belonged to "
            "a roommate. No credible evidence was presented to support this claim."
        ),
        "Wrongful Termination": (
            "The plaintiff filed a wrongful termination suit alleging discrimination. "
            "The plaintiff presented emails showing discriminatory comments by supervisors. "
            "Performance reviews were inconsistent with prior evaluations. "
            "Three colleagues testified to witnessing discriminatory treatment. "
            "The company failed to follow its own disciplinary procedures."
        ),
        "Fraud Acquittal": (
            "The defendant was charged with securities fraud. However the prosecution "
            "failed to prove criminal intent beyond reasonable doubt. The defendant "
            "presented evidence of good faith business dealings and reliance on "
            "professional advice. Multiple financial experts testified the transactions "
            "were commercially reasonable. No personal financial gain was established."
        ),
    }
    selected = st.selectbox("Load example", ["— select —"] + list(examples))
    if selected != "— select —":
        st.session_state["example_text"] = examples[selected]


# ─────────────────────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────────────────────

st.markdown('<p class="main-title">⚖️ LexAI Legal Judgment Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-powered case outcome prediction · Similar case retrieval · Legal reasoning</p>', unsafe_allow_html=True)
st.divider()

# ── Input ─────────────────────────────────────────────────────
default_text = st.session_state.get("example_text", "")
case_text = st.text_area(
    "📄 Enter legal case description",
    value=default_text,
    height=220,
    placeholder=(
        "Paste or type the legal case facts here…\n\n"
        "Include: charges, evidence, defendant background, "
        "witness statements, and any relevant circumstances."
    ),
    key="case_text_area",
)
char_count = len(case_text)
st.caption(f"{char_count} characters  |  minimum 20 required")

analyse_btn = st.button(
    "🔍 Analyse Case",
    type="primary",
    disabled=char_count < 20,
    use_container_width=True,
)

# ─────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────

if analyse_btn and case_text.strip():
    with st.spinner("Running full pipeline — this may take a few seconds …"):
        result = call_predict_api(case_text, top_k, use_llm)

    if result:
        st.divider()

        # ── 1. Verdict banner ─────────────────────────────────
        label = result["predicted_label"]
        confidence = result["confidence"]
        is_guilty = "not" not in label.lower()
        verdict_class = "verdict-guilty" if is_guilty else "verdict-not-guilty"
        label_display = label.replace("_", " ").upper()

        st.markdown(
            f'<div class="verdict-box {verdict_class}">'
            f'<div class="verdict-label">{label_display}</div>'
            f'<div style="font-size:0.9rem;color:#555;margin-top:4px">'
            f'Confidence: {confidence:.1%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── 2. Metrics row ────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.plotly_chart(make_gauge(confidence, "Confidence", "#4a6cf7"), use_container_width=True)

        probs = result.get("probabilities", {})
        if probs:
            m2.plotly_chart(make_prob_bar(probs), use_container_width=True)

        # Derived metrics
        with m3:
            sim_cases = result.get("similar_cases", [])
            avg_sim = (
                sum(c["similarity_score"] for c in sim_cases) / len(sim_cases)
                if sim_cases else 0
            )
            st.markdown(
                f'<div style="padding:1.5rem 0.5rem;text-align:center">'
                f'<div class="metric-value">{avg_sim:.2%}</div>'
                f'<div class="metric-label">Avg. Similarity</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with m4:
            st.markdown(
                f'<div style="padding:1.5rem 0.5rem;text-align:center">'
                f'<div class="metric-value">{len(sim_cases)}</div>'
                f'<div class="metric-label">Cases Retrieved</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ── 3. Similar cases + Reasoning (two columns) ────────
        col_cases, col_reason = st.columns([1, 1], gap="large")

        with col_cases:
            st.markdown("### 📂 Similar Past Cases")
            if sim_cases:
                for c in sim_cases:
                    badge_cls = "badge-notguilty" if "not" in c["label"] else "badge-guilty"
                    badge_txt = c["label"].replace("_", " ").upper()
                    snippet   = c["case_text"][:250] + " …" if len(c["case_text"]) > 250 else c["case_text"]
                    st.markdown(
                        f'<div class="case-card">'
                        f'<div class="case-card-title">#{c["rank"]}  {c["case_id"]}'
                        f'  <span class="badge {badge_cls}">{badge_txt}</span>'
                        f'  &nbsp;<small style="color:#8899bb">sim={c["similarity_score"]:.3f}</small>'
                        f'</div>'
                        f'<div style="margin-top:0.4rem;font-size:0.85rem;color:#4a5568;line-height:1.6">'
                        f'{snippet}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No similar cases retrieved.")

        with col_reason:
            st.markdown("### 🧠 Legal Reasoning")
            reasoning = result.get("reasoning", "")
            if reasoning:
                st.markdown(
                    f'<div class="reasoning-box">{reasoning.replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning("No reasoning generated.")

        # ── 4. Raw JSON expander ──────────────────────────────
        with st.expander("🔬 Raw API Response (JSON)"):
            st.json(result)

# ── Empty state ───────────────────────────────────────────────
else:
    st.info(
        "👆 Enter a case description above and click **Analyse Case** "
        "to run the full ML prediction pipeline."
    )

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<div style="text-align:center;font-size:0.78rem;color:#aaa">'
    'LexAI Legal Judgment Prediction System · '
    'Legal Longformer · FAISS · Logistic Regression · RAG · FastAPI · Streamlit'
    '</div>',
    unsafe_allow_html=True,
)
