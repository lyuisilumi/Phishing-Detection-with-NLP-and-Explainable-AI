from __future__ import annotations

from contextlib import asynccontextmanager
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
# Evita que a pasta local Src/transformers sombreie o pacote 'transformers' do Hugging Face
sys.path = [p for p in sys.path if Path(p if p else ".").resolve() != CURRENT_DIR]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from Src.predict import AVAILABLE_MODELS, get_pipeline
from Src.explain import PhishingExplainer


class EmailAnalysisRequest(BaseModel):
    sender: str = Field(default="", description="Nome e endereço de e-mail do remetente")
    subject: str = Field(default="", description="Título / Assunto do e-mail")
    body: str = Field(..., min_length=1, description="Corpo do e-mail a ser analisado pelos modelos")
    model: str = Field(
        default="distilbert",
        description="Identificador do modelo de IA (distilbert, roberta_multitask, roberta_baseline, distilbert_social, bilstm, bilstm_social, lstm, lstm_social)",
    )


class HighlightItem(BaseModel):
    start: int
    end: int
    text: str
    category: str
    label: str
    mitre: str
    weight: float
    reason: str
    transformer_saliency: Optional[float] = None


class HeaderAnomalyItem(BaseModel):
    field: str
    severity: str
    detail: str


class EmailAnalysisResponse(BaseModel):
    verdict: str
    label: int
    phishing_probability: float
    phishing_percentage: float
    confidence: float
    confidence_percentage: float
    raw_transformer_probability: float
    raw_model_probability: Optional[float] = None
    social_engineering_score: float
    language_detected: str
    inference_time_ms: float
    model_used: Dict[str, Any]
    highlights: List[HighlightItem]
    tactic_scores: Dict[str, float]
    header_anomalies: List[HeaderAnomalyItem]
    social_features_summary: Dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pré-carrega o modelo campeão (DistilBERT) na inicialização do servidor."""
    try:
        pipe = get_pipeline()
        pipe.get_model_bundle("distilbert")
        print("[OK] Modelo padrão 'distilbert' pré-carregado com sucesso na memória.")
    except Exception as exc:
        print(f"[AVISO] Falha ao pré-carregar modelo padrão no startup: {exc}")
    yield


app = FastAPI(
    title="PhishGuard XAI — API de Detecção de Phishing com Transformers e Deep Learning",
    description="Back-end de inferência NLP (DistilBERT, RoBERTa, BiLSTM e LSTM) e Explainable AI (XAI) para o TCC de Ciência da Computação.",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
@app.get("/health")
def health_check() -> Dict[str, Any]:
    pipe = get_pipeline()
    return {
        "status": "ok",
        "device": str(pipe.device),
        "loaded_models": list(pipe._cache.keys()),
        "available_models": list(AVAILABLE_MODELS.keys()),
    }


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    return {
        "models": list(AVAILABLE_MODELS.values()),
        "categories": PhishingExplainer.CATEGORY_METADATA,
    }


@app.post("/api/analyze", response_model=EmailAnalysisResponse)
@app.post("/analyze", response_model=EmailAnalysisResponse)
@app.post("/api/predict", response_model=EmailAnalysisResponse)
@app.post("/predict", response_model=EmailAnalysisResponse)
def analyze_email_endpoint(payload: EmailAnalysisRequest) -> Dict[str, Any]:
    if not payload.body or not payload.body.strip():
        raise HTTPException(status_code=400, detail="O corpo do e-mail (body) não pode estar vazio.")

    if payload.model not in AVAILABLE_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Modelo inválido '{payload.model}'. Modelos disponíveis: {', '.join(AVAILABLE_MODELS.keys())}",
        )

    try:
        pipe = get_pipeline()
        result = pipe.analyze_email(
            sender=payload.sender,
            subject=payload.subject,
            body=payload.body,
            model_id=payload.model,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro durante a inferência do modelo: {str(exc)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
