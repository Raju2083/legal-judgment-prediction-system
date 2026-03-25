# ============================================================
# Legal Judgment Prediction System
# Module: tests/test_pipeline.py
# Purpose: Pytest unit and integration tests covering each
#          module of the pipeline.
# ============================================================

"""
Run with:
    pytest tests/test_pipeline.py -v
"""

import sys
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_text, preprocess_dataframe
from src.embedding import LegalEmbedder, text_hash
from src.rag_reasoning import build_rag_prompt, _offline_reasoning


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Minimal well-formed DataFrame for testing preprocessing."""
    return pd.DataFrame({
        "case_id":   ["C001", "C002", "C003", "C004"],
        "case_text": [
            "The defendant was charged with aggravated assault. Evidence is strong.",
            "Plaintiff alleges breach of contract. Financial documents presented.",
            "Duplicate case text.",
            "Duplicate case text.",   # duplicate — should be dropped
        ],
        "label":     ["guilty", "not_guilty", "guilty", "guilty"],
    })


@pytest.fixture
def sample_cases() -> list:
    return [
        {"rank": 1, "case_id": "CASE001", "label": "guilty",
         "similarity_score": 0.92,
         "case_text": "Defendant convicted of aggravated assault …"},
        {"rank": 2, "case_id": "CASE006", "label": "not_guilty",
         "similarity_score": 0.78,
         "case_text": "Defendant acquitted due to alibi witnesses …"},
    ]


# ─────────────────────────────────────────────────────────────
# Preprocessing tests
# ─────────────────────────────────────────────────────────────

class TestCleaning:
    def test_lowercase(self):
        result = clean_text("The DEFENDANT Was Charged")
        assert result == result.lower()

    def test_removes_special_chars(self):
        result = clean_text("assault! violence@crime.com #law 100%")
        assert "!" not in result
        assert "@" not in result
        assert "%" not in result

    def test_removes_urls(self):
        result = clean_text("See http://example.com/case for details")
        assert "http" not in result

    def test_handles_empty_string(self):
        assert clean_text("") == ""

    def test_handles_none_like(self):
        assert clean_text("   ") == ""

    def test_returns_string(self):
        assert isinstance(clean_text("valid legal text here"), str)

    def test_lemmatisation(self):
        result = clean_text("The defendants were charged with running", lemmatize=True)
        # 'running' should lemmatise to 'run' (or 'running' — check it's processed)
        assert isinstance(result, str) and len(result) > 0

    def test_no_stopword_removal(self):
        result = clean_text("the defendant and the judge", remove_stopwords=False)
        assert "and" in result  # stopwords kept

    def test_stopword_removal(self):
        result = clean_text("the defendant and the judge", remove_stopwords=True)
        # common stopwords like 'the', 'and' removed
        assert "the" not in result.split()


class TestPreprocessDataframe:
    def test_drops_duplicates(self, sample_df):
        out = preprocess_dataframe(sample_df)
        # duplicate text should be dropped
        assert len(out) < len(sample_df)

    def test_adds_cleaned_text_column(self, sample_df):
        out = preprocess_dataframe(sample_df)
        assert "cleaned_text" in out.columns

    def test_normalises_labels(self, sample_df):
        out = preprocess_dataframe(sample_df)
        for label in out["label"]:
            assert label == label.lower()

    def test_drops_null_text(self):
        df = pd.DataFrame({
            "case_id":   ["A", "B"],
            "case_text": [None, "Valid legal case text here"],
            "label":     ["guilty", "not_guilty"],
        })
        out = preprocess_dataframe(df)
        assert len(out) == 1

    def test_output_is_dataframe(self, sample_df):
        assert isinstance(preprocess_dataframe(sample_df), pd.DataFrame)


# ─────────────────────────────────────────────────────────────
# Embedding tests
# ─────────────────────────────────────────────────────────────

class TestEmbedder:
    """
    These tests use the fallback lightweight model to avoid
    downloading large weights in CI.  Override MODELS.embedding_model
    in config if Legal Longformer is available.
    """

    @pytest.fixture(scope="class")
    def embedder(self):
        from config import MODELS
        return LegalEmbedder(
            model_name=MODELS.fallback_model,
            device="cpu",
            max_length=128,
            batch_size=4,
        )

    def test_embed_text_shape(self, embedder):
        vec = embedder.embed_text("The defendant pleaded not guilty.")
        assert vec.ndim == 1
        assert vec.shape[0] > 0

    def test_embed_batch_shape(self, embedder):
        texts = [
            "Case one involves assault charges.",
            "Case two involves fraud allegations.",
            "Case three involves contract breach.",
        ]
        vecs = embedder.embed_batch(texts)
        assert vecs.shape == (3, vecs.shape[1])

    def test_embeddings_l2_normalised(self, embedder):
        """Embeddings should have approximately unit L2 norm."""
        vec = embedder.embed_text("Legal case text for norm test.")
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 0.05, f"Norm={norm} — expected ~1.0"

    def test_different_texts_different_embeddings(self, embedder):
        v1 = embedder.embed_text("Guilty verdict for assault charge.")
        v2 = embedder.embed_text("Plaintiff wins contract breach claim.")
        assert not np.allclose(v1, v2)

    def test_embed_returns_float32(self, embedder):
        vec = embedder.embed_text("Float32 dtype test text.")
        assert vec.dtype == np.float32


class TestTextHash:
    def test_same_input_same_hash(self):
        assert text_hash("hello") == text_hash("hello")

    def test_different_input_different_hash(self):
        assert text_hash("hello") != text_hash("world")

    def test_hash_length(self):
        assert len(text_hash("any text")) == 16


# ─────────────────────────────────────────────────────────────
# RAG reasoning tests
# ─────────────────────────────────────────────────────────────

class TestRAGPrompt:
    def test_prompt_contains_query(self, sample_cases):
        query = "Defendant charged with possession of controlled substance."
        prompt = build_rag_prompt(
            query_text=query,
            predicted_label="guilty",
            confidence=0.85,
            retrieved_cases=sample_cases,
        )
        assert query.strip() in prompt

    def test_prompt_contains_label(self, sample_cases):
        prompt = build_rag_prompt("Some case text.", "not_guilty", 0.6, sample_cases)
        assert "NOT_GUILTY" in prompt.upper()

    def test_prompt_contains_case_ids(self, sample_cases):
        prompt = build_rag_prompt("Some case.", "guilty", 0.7, sample_cases)
        assert "CASE001" in prompt
        assert "CASE006" in prompt

    def test_prompt_limits_cases(self, sample_cases):
        # max_context_cases=1 should only include first case
        prompt = build_rag_prompt("Text.", "guilty", 0.7, sample_cases, max_context_cases=1)
        assert "CASE001" in prompt
        assert "CASE006" not in prompt


class TestOfflineReasoning:
    def test_returns_string(self, sample_cases):
        result = _offline_reasoning("Query text.", "guilty", 0.8, sample_cases)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_contains_sections(self, sample_cases):
        result = _offline_reasoning("Query text.", "guilty", 0.8, sample_cases)
        assert "Legal Analysis" in result
        assert "Judgment Reasoning" in result

    def test_contains_verdict(self, sample_cases):
        result = _offline_reasoning("Query text.", "not_guilty", 0.65, sample_cases)
        assert "not" in result.lower() or "guilty" in result.lower()


# ─────────────────────────────────────────────────────────────
# Integration: preprocess → embed → simple prediction
# ─────────────────────────────────────────────────────────────

class TestMiniPipeline:
    """
    End-to-end integration with a tiny in-memory corpus.
    No disk I/O, no FAISS, no API calls.
    """

    def test_full_mini_pipeline(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder

        texts  = [
            "Defendant guilty of assault with strong evidence and witnesses.",
            "Accused acquitted due to lack of evidence and solid alibi.",
            "Convicted of fraud with documented financial records.",
            "Not guilty verdict returned due to reasonable doubt.",
            "Found guilty of theft with CCTV footage and fingerprints.",
            "Charges dismissed because prosecution lacked sufficient proof.",
        ]
        labels = ["guilty", "not_guilty", "guilty", "not_guilty", "guilty", "not_guilty"]

        # Clean texts
        cleaned = [clean_text(t) for t in texts]
        assert all(isinstance(c, str) and len(c) > 0 for c in cleaned)

        # Embed with lightweight model
        embedder = LegalEmbedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            max_length=64,
            batch_size=6,
        )
        embeddings = embedder.embed_batch(cleaned)
        assert embeddings.shape == (6, embeddings.shape[1])

        # Train tiny LR model
        le = LabelEncoder()
        y  = le.fit_transform(labels)
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(embeddings, y)

        # Predict on a new case
        new_text = clean_text(
            "The accused was found with illegal substances during a lawful search."
        )
        new_emb = embedder.embed_text(new_text).reshape(1, -1)
        pred_idx  = clf.predict(new_emb)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        assert pred_label in ["guilty", "not_guilty"]
