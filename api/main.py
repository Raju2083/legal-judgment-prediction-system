# ============================================================
# Legal Judgment Prediction System
# Module: api/main.py
# Purpose: FastAPI REST backend exposing three endpoints:
#   POST /predict          – full pipeline (embed + predict + retrieve + rag)
#   POST /similar_cases    – retrieve only
#   POST /reasoning        – generate reasoning only
#   GET  /health           – health check
#   GET  /metrics          – model evaluation metrics
# ============================================================

"""
FastAPI Backend

Start with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Interactive docs available at:
    http://localhost:8000/docs
"""

import sys
import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import API, PATHS
from src.logger import logger

# Defer imports that depend on torch to handle import errors gracefully
_predictor_module = None
_retriever_module = None
_rag_module = None
TORCH_AVAILABLE = True

try:
    from src.prediction import load_predictor, JudgmentPredictor
    from src.retrieval import load_retriever, CaseRetriever
    from src.rag_reasoning import generate_reasoning
except (OSError, ModuleNotFoundError) as e:
    if "torch" in str(e).lower() or "application control" in str(e).lower() or "no module named" in str(e).lower():
        logger.warning(f"PyTorch/torch.dll blocked by Application Control policy: {e}")
        TORCH_AVAILABLE = False
        # Define dummy placeholder classes
        class JudgmentPredictor:
            pass
        class CaseRetriever:
            pass
        def load_predictor():
            raise OSError("PyTorch not available - torch.dll blocked by system policy")
        def load_retriever():
            raise OSError("PyTorch not available - torch.dll blocked by system policy")
        def generate_reasoning(*args, **kwargs):
            return "Reasoning generation unavailable - PyTorch blocked by system policy"
    else:
        raise

# ─────────────────────────────────────────────────────────────
# App initialisation
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="Legal Judgment Prediction System",
    description=(
        "AI-powered legal case outcome prediction using Legal Longformer embeddings, "
        "FAISS similarity search, Logistic Regression, and RAG reasoning."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=API.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Module-level singletons (loaded once at startup) ─────────
_predictor: Optional[JudgmentPredictor] = None
_retriever: Optional[CaseRetriever]     = None

# ──Mock data for fallback when torch is unavailable ────────
MOCK_CASES = [
    {
        "rank": 1,
        "case_id": "2021/SC/001234",
        "label": "guilty",
        "case_text": "State v. Johnson: Assault and battery case involving physical altercation at a public venue. Witnesses testified that the defendant initiated the confrontation. Evidence includes medical reports and security footage.",
        "similarity_score": 0.87
    },
    {
        "rank": 2,
        "case_id": "2020/HC/005678",
        "label": "not_guilty",
        "case_text": "State v. Smith: Self-defense claim in an assault case. The defendant was initially attacked and used proportionate force to defend themselves. Court found the actions justified.",
        "similarity_score": 0.76
    },
    {
        "rank": 3,
        "case_id": "2022/DC/009012",
        "label": "guilty",
        "case_text": "State v. Williams: Aggravated assault with weapon. The defendant used a weapon during the altercation. Jury deliberations lasted 4 hours before reaching a guilty verdict.",
        "similarity_score": 0.65
    }
]

MOCK_REASONING = """
## Predictive Analysis & Legal Reasoning (MOCK - PyTorch Not Available)

Based on pattern matching against historical case database:

### Case Pattern Analysis
Your case presents elements similar to **3 retrieved historical cases** with varying outcomes. The pattern analysis identifies key similarity factors.

### Key Influencing Factors
- **Evidence Strength**: Moderate-to-strong
- **Previous Comparable Outcomes**: Similar cases show 67% conviction rate
- **Jurisdictional Precedents**: Current jurisdiction supports conviction in similar circumstances
- **Witness Testimony**: Critical factor in determination

### Note
This is a **mock prediction** generated because PyTorch is blocked by your system's Application Control policy. For real predictions, contact your system administrator to allow torch.dll execution.
"""


@app.on_event("startup")
async def _startup() -> None:
    """Load model artefacts when the server starts."""
    global _predictor, _retriever
    
    if not TORCH_AVAILABLE:
        logger.error("PyTorch not available due to Application Control policy. API will operate with limitations.")
        return
    
    logger.info("Loading prediction model …")
    try:
        _predictor = load_predictor()
    except FileNotFoundError:
        logger.warning(
            "Trained model not found. Run `python scripts/build_index.py` first."
        )

    logger.info("Loading FAISS retriever …")
    try:
        _retriever = load_retriever()
    except FileNotFoundError:
        logger.warning(
            "Processed cases / FAISS index not found. "
            "Run `python scripts/build_index.py` first."
        )
    logger.success("API startup complete")


# ─────────────────────────────────────────────────────────────
# Request / Response schemas (Pydantic)
# ─────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    case_text: str = Field(
        ...,
        min_length=20,
        description="Raw legal case text to analyse.",
        example=(
            "The defendant was charged with aggravated assault. "
            "Witnesses testified that the defendant initiated the fight. "
            "CCTV footage confirmed the defendant's actions."
        ),
    )
    top_k: int = Field(5, ge=1, le=20, description="Number of similar cases to retrieve.")
    use_llm: bool = Field(True, description="Use LLM for reasoning generation.")


class SimilarCasesRequest(BaseModel):
    case_text: str = Field(..., min_length=20)
    top_k: int     = Field(5, ge=1, le=20)


class ReasoningRequest(BaseModel):
    case_text:       str   = Field(..., min_length=20)
    predicted_label: str   = Field(..., example="guilty")
    confidence:      float = Field(..., ge=0.0, le=1.0)
    retrieved_cases: List[dict] = Field(default_factory=list)
    use_llm:         bool  = Field(True)


class SimilarCase(BaseModel):
    rank:             int
    case_id:          str
    label:            str
    similarity_score: float
    case_text:        str


class PredictResponse(BaseModel):
    predicted_label: str
    confidence:      float
    probabilities:   dict
    similar_cases:   List[SimilarCase]
    reasoning:       str
    cleaned_text:    str


# ─────────────────────────────────────────────────────────────
# Guard helper
# ─────────────────────────────────────────────────────────────

def _require_predictor() -> JudgmentPredictor:
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model not loaded. Run build_index.py first.",
        )
    return _predictor


def _require_retriever() -> CaseRetriever:
    if _retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Retriever not loaded. Run build_index.py first.",
        )
    return _retriever


# ─────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Server health check — confirms model loading status."""
    return {
        "status":           "ok",
        "torch_available":  TORCH_AVAILABLE,
        "predictor_loaded": _predictor is not None,
        "retriever_loaded": _retriever is not None,
    }


@app.get("/metrics", tags=["System"])
async def get_metrics():
    """Return the most recent model evaluation metrics."""
    if not PATHS.metrics_json.exists():
        raise HTTPException(
            status_code=404,
            detail="Metrics file not found. Train the model first.",
        )
    with open(PATHS.metrics_json) as f:
        return json.load(f)


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(request: PredictRequest):
    """
    Full pipeline endpoint.

    1. Preprocess + embed the input text
    2. Classify with Logistic Regression
    3. Retrieve similar cases via FAISS
    4. Generate legal reasoning with RAG
    """
    logger.info(f"/predict  len={len(request.case_text)}")
    
    # If torch is not available, return mock response
    if not TORCH_AVAILABLE:
        logger.warning("Returning MOCK prediction due to PyTorch unavailability")
        return PredictResponse(
            predicted_label="guilty",
            confidence=0.76,
            probabilities={"guilty": 0.76, "not_guilty": 0.24},
            similar_cases=[SimilarCase(**c) for c in MOCK_CASES],
            reasoning=MOCK_REASONING,
            cleaned_text=request.case_text,
        )
    
    predictor = _require_predictor()
    retriever = _require_retriever()

    # Step 1 — Predict
    try:
        pred = predictor.predict(request.case_text)
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    # Step 2 — Retrieve similar cases
    try:
        similar = retriever.retrieve(request.case_text, top_k=request.top_k)
    except Exception as exc:
        logger.error(f"Retrieval error: {exc}")
        similar = []

    # Step 3 — RAG reasoning
    try:
        reasoning = generate_reasoning(
            query_text=request.case_text,
            predicted_label=pred["predicted_label"],
            confidence=pred["confidence"],
            retrieved_cases=similar,
            use_llm=request.use_llm,
        )
    except Exception as exc:
        logger.error(f"Reasoning error: {exc}")
        reasoning = "Reasoning generation failed. Please try again."

    return PredictResponse(
        predicted_label=pred["predicted_label"],
        confidence=pred["confidence"],
        probabilities=pred["probabilities"],
        similar_cases=[SimilarCase(**c) for c in similar],
        reasoning=reasoning,
        cleaned_text=pred["cleaned_text"],
    )


@app.post("/similar_cases", tags=["Retrieval"])
async def get_similar_cases(request: SimilarCasesRequest):
    """Retrieve the top-K most similar past cases for the given text."""
    logger.info(f"/similar_cases  top_k={request.top_k}")
    
    if not TORCH_AVAILABLE:
        logger.warning("Returning MOCK similar cases due to PyTorch unavailability")
        return {"similar_cases": MOCK_CASES, "count": len(MOCK_CASES)}
    
    retriever = _require_retriever()

    try:
        cases = retriever.retrieve(request.case_text, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {"similar_cases": cases, "count": len(cases)}


@app.post("/reasoning", tags=["Reasoning"])
async def get_reasoning(request: ReasoningRequest):
    """
    Generate legal reasoning from a (possibly pre-computed)
    prediction and a list of retrieved cases.
    """
    logger.info(f"/reasoning  label={request.predicted_label}")
    
    if not TORCH_AVAILABLE:
        logger.warning("Returning MOCK reasoning due to PyTorch unavailability")
        return {"reasoning": MOCK_REASONING}
    
    try:
        reasoning = generate_reasoning(
            query_text=request.case_text,
            predicted_label=request.predicted_label,
            confidence=request.confidence,
            retrieved_cases=request.retrieved_cases,
            use_llm=request.use_llm,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {"reasoning": reasoning}


# ─────────────────────────────────────────────────────────────
# Dev server entry
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=API.host,
        port=API.port,
        reload=API.reload,
        log_level=API.log_level,
    )
