#!/usr/bin/env python
# ============================================================
# Legal Judgment Prediction System
# Script: scripts/build_index.py
# Purpose: One-command bootstrap:
#   1. Preprocess dataset
#   2. Build Legal Longformer embeddings (or load cache)
#   3. Build FAISS index
#   4. Train Logistic Regression
#   5. Print evaluation metrics
#
# Usage:
#   python scripts/build_index.py
#   python scripts/build_index.py --force     # rebuild everything from scratch
# ============================================================

import sys
import argparse
import time
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import PATHS
from src.logger import logger
from src.preprocessing import load_and_preprocess
from src.embedding import build_embeddings
from src.retrieval import build_faiss_index
from src.prediction import JudgmentPredictor


def main(force: bool = False) -> None:
    start = time.time()

    logger.info("=" * 60)
    logger.info(" Legal Judgment Prediction System — Build Pipeline")
    logger.info("=" * 60)

    # ── Step 1: Preprocess ────────────────────────────────────
    logger.info("\n[1/4] Preprocessing dataset …")
    df = load_and_preprocess(save=True)
    logger.success(f"      {len(df)} cases ready")

    # ── Step 2: Build embeddings ──────────────────────────────
    logger.info("\n[2/4] Generating / loading embeddings …")
    embeddings = build_embeddings(
        texts    = df["cleaned_text"].tolist(),
        case_ids = df["case_id"].tolist(),
        force_rebuild = force,
    )
    logger.success(f"      Embeddings shape: {embeddings.shape}")

    # ── Step 3: Build FAISS index ─────────────────────────────
    logger.info("\n[3/4] Building FAISS index …")
    build_faiss_index(embeddings, force_rebuild=force)
    logger.success(f"      FAISS index saved → {PATHS.faiss_index}")

    # ── Step 4: Train model ───────────────────────────────────
    logger.info("\n[4/4] Training Logistic Regression classifier …")
    predictor = JudgmentPredictor()
    metrics   = predictor.train(
        embeddings = embeddings,
        labels     = df["label"].tolist(),
        evaluate   = True,
    )
    predictor.save()

    # ── Summary ───────────────────────────────────────────────
    elapsed = time.time() - start
    logger.info("\n" + "=" * 60)
    logger.success(" Build complete!")
    logger.info(f" Elapsed time      : {elapsed:.1f}s")
    logger.info(f" Test Accuracy     : {metrics.get('accuracy', 'N/A')}")
    logger.info(f" F1 (macro)        : {metrics.get('f1_macro', 'N/A')}")
    logger.info(f" ROC-AUC           : {metrics.get('roc_auc', 'N/A')}")
    logger.info(f" CV Accuracy       : "
                f"{metrics.get('cv_accuracy_mean', 'N/A')} "
                f"± {metrics.get('cv_accuracy_std', 'N/A')}")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("  Start API    : uvicorn api.main:app --reload")
    logger.info("  Start UI     : streamlit run frontend/app.py")
    logger.info("  Run tests    : pytest tests/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build the Legal Judgment Prediction System index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild of all artefacts (embeddings, index, model)",
    )
    args = parser.parse_args()
    main(force=args.force)
