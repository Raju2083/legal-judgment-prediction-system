# ============================================================
# Legal Judgment Prediction System - MOCK API
# Purpose: FastAPI REST backend for testing without torch
# ============================================================

"""
FastAPI Mock Backend (no torch required)

Start with:
    uvicorn api.main_mock:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import json
from pathlib import Path

app = FastAPI(
    title="Legal Judgment Prediction System [MOCK]",
    description="Mock API for testing without ML models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response schemas
class PredictRequest(BaseModel):
    case_text: str = Field(..., min_length=20, description="Legal case text")
    top_k: int = 3
    use_llm: bool = True

class SimilarCasesRequest(BaseModel):
    case_text: str = Field(..., min_length=20, description="Legal case text")

class PredictResponse(BaseModel):
    predicted_label: str
    confidence: float
    similar_cases: List[dict]
    reasoning: str
    probabilities: dict = {"guilty": 0.76, "not_guilty": 0.24}

class HealthResponse(BaseModel):
    status: str
    mode: str

# Mock data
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
## Predictive Analysis & Legal Reasoning

Based on the analysis of your case and similar historical cases:

### Case Pattern Analysis
Your case presents elements similar to **3 retrieved historical cases** with varying outcomes. The pattern analysis identifies key similarity factors and distinguishes your case based on procedural and factual elements.

### Key Influencing Factors
- **Evidence Strength**: The case contains moderate-to-strong evidence
- **Previous Comparable Outcomes**: Similar cases show 67% conviction rate
- **Jurisdictional Precedents**: Current jurisdiction tends to support strict liability in similar circumstances
- **Witness Testimony**: Credibility of witness statements is a critical factor

### Predictive Assessment
The machine learning model predicts a **GUILTY** outcome based on:
1. Similarity to cases CASE_001 and CASE_003 (both guilty)
2. Pattern matching with historical conviction factors
3. Evidence strength indicators

### Confidence Assessment
The prediction confidence is **76%** reflecting:
- Strong similarity to comparable cases with clear precedents
- Some uncertainty due to case-specific mitigating factors
- Variation in outcomes among similar historical cases

### Important Disclaimer
This prediction is based on statistical patterns and should not be considered legal advice. Consult with a qualified attorney for professional legal guidance.
"""

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "mode": "MOCK (torch disabled due to Application Control policy)"
    }

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Full prediction pipeline (mock)"""
    return {
        "predicted_label": "guilty",
        "confidence": 0.76,
        "similar_cases": MOCK_CASES,
        "reasoning": MOCK_REASONING,
        "probabilities": {"guilty": 0.76, "not_guilty": 0.24}
    }

@app.post("/similar_cases")
async def similar_cases(request: SimilarCasesRequest):
    """Retrieve similar cases (mock)"""
    return {
        "similar_cases": MOCK_CASES,
        "count": len(MOCK_CASES)
    }

@app.post("/reasoning")
async def reasoning(request: SimilarCasesRequest):
    """Generate reasoning (mock)"""
    return {
        "reasoning": MOCK_REASONING,
        "confidence": 0.76
    }

@app.get("/metrics")
async def metrics():
    """Get model metrics"""
    return {
        "accuracy": 0.82,
        "precision": 0.79,
        "recall": 0.85,
        "f1_score": 0.82,
        "mode": "MOCK"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
