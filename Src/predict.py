from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parent
# Evita que a pasta local Src/transformers sombreie o pacote 'transformers' do Hugging Face
sys.path = [p for p in sys.path if Path(p if p else ".").resolve() != CURRENT_DIR]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from Src.features import FeatureExtractor
from Src.explain import PhishingExplainer
from Src.deep_learning.keras_torch_loader import KerasTextTokenizer, RecurrentPhishingModel
from Src.transformers.distilbert.engenharia.model_distilbert_social import DistilBertSocial
from Src.transformers.roberta.texto.roberta_baseline.model_roberta import RobertaBaseline
from Src.transformers.roberta.engenharia.roberta_multitask.model_roberta_mt import RobertaMultiTask
from Src.transformers.bert.texto.bert_baseline.model_bert import BertBaseline
from Src.transformers.bert.engenharia.model_bert_social import BertSocialModel


# Ordem exata das 33 features no Data/Processed/naser_features.csv e estatísticas MinMax do treino
SOCIAL_FEATURE_ORDER = [
    "count_urgency_words", "has_urgency",
    "count_fear_words", "has_fear",
    "count_authority_words", "has_authority",
    "count_action_words", "has_action",
    "count_reward_words", "has_reward",
    "has_sensitive_request", "has_technical_terms",
    "num_links", "has_link",
    "num_domains", "domain_count", "has_domain_keyword",
    "has_ip_url", "has_shortened_url",
    "num_words", "text_length", "avg_word_length", "num_unique_words",
    "num_uppercase_words", "uppercase_ratio", "has_all_caps_words",
    "num_exclamations", "num_questions", "has_many_exclamations",
    "lexical_diversity", "max_word_repetition",
    "has_reply_pattern", "has_forward_pattern",
]

SOCIAL_MINMAX_STATS: Dict[str, Tuple[float, float]] = {
    "count_urgency_words": (0.0, 10.0),
    "has_urgency": (0.0, 1.0),
    "count_fear_words": (0.0, 6.0),
    "has_fear": (0.0, 1.0),
    "count_authority_words": (0.0, 23.0),
    "has_authority": (0.0, 1.0),
    "count_action_words": (0.0, 11.0),
    "has_action": (0.0, 1.0),
    "count_reward_words": (0.0, 14.0),
    "has_reward": (0.0, 1.0),
    "has_sensitive_request": (0.0, 1.0),
    "has_technical_terms": (0.0, 1.0),
    "num_links": (0.0, 26.0),
    "has_link": (0.0, 1.0),
    "num_domains": (0.0, 26.0),
    "domain_count": (0.0, 26.0),
    "has_domain_keyword": (0.0, 1.0),
    "has_ip_url": (0.0, 1.0),
    "has_shortened_url": (0.0, 1.0),
    "num_words": (5.0, 1163.0),
    "text_length": (20.0, 20947.0),
    "avg_word_length": (2.0417, 64.5714),
    "num_unique_words": (3.0, 437.0),
    "num_uppercase_words": (0.0, 10.0),
    "uppercase_ratio": (0.0, 0.2),
    "has_all_caps_words": (0.0, 1.0),
    "num_exclamations": (0.0, 71.0),
    "num_questions": (0.0, 780.0),
    "has_many_exclamations": (0.0, 1.0),
    "lexical_diversity": (0.1099, 1.0),
    "max_word_repetition": (1.0, 10.0),
    "has_reply_pattern": (0.0, 1.0),
    "has_forward_pattern": (0.0, 1.0),
}

AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "distilbert": {
        "id": "distilbert",
        "family": "transformer",
        "name": "DistilBERT (Texto Puro)",
        "badge": "Rápido & Leve • 98.21% Acc",
        "architecture": "DistilBertForSequenceClassification",
        "accuracy": 0.9821,
        "precision": 0.9852,
        "recall": 0.9790,
        "f1_score": 0.9821,
        "description": "Modelo Transformer compacto com 98.21% de acurácia e 98.21% de F1-score no conjunto de teste.",
    },
    "roberta_multitask": {
        "id": "roberta_multitask",
        "family": "transformer",
        "name": "RoBERTa Híbrido Multi-Task (Texto + Eng. Social)",
        "badge": "Multi-Task • 98.42% Acc",
        "architecture": "RobertaMultiTask (Dual Head)",
        "accuracy": 0.9842,
        "precision": 0.9855,
        "recall": 0.9830,
        "f1_score": 0.9842,
        "description": "Arquitetura Multi-Task que classifica phishing e prevê simultaneamente 33 indicadores de engenharia social.",
    },
    "roberta_baseline": {
        "id": "roberta_baseline",
        "family": "transformer",
        "name": "RoBERTa Baseline (Texto Puro)",
        "badge": "Alta Robustez • 98.50% Acc",
        "architecture": "RobertaBaseline",
        "accuracy": 0.9850,
        "precision": 0.9805,
        "recall": 0.9895,
        "f1_score": 0.9850,
        "description": "Encoder RoBERTa-base focado exclusivamente em representações semânticas profundas do corpo do e-mail.",
    },
    "distilbert_social": {
        "id": "distilbert_social",
        "family": "transformer",
        "name": "DistilBERT Híbrido Late Fusion (Texto + Eng. Social)",
        "badge": "Campeão Global • 98.57% Acc",
        "architecture": "DistilBertSocial (768 + 33 dims)",
        "accuracy": 0.9857,
        "precision": 0.9862,
        "recall": 0.9852,
        "f1_score": 0.9857,
        "description": "Campeão global do TCC (98.57% de acurácia), concatenando embeddings [CLS] do DistilBERT com 33 features de Engenharia Social.",
    },
    "bilstm": {
        "id": "bilstm",
        "family": "deep_learning",
        "name": "BiLSTM (Texto Puro)",
        "badge": "Bidirecional • 96.43% Acc",
        "architecture": "Embedding(128) + Bidirectional LSTM(64)",
        "accuracy": 0.9643,
        "precision": 0.9710,
        "recall": 0.9730,
        "f1_score": 0.9720,
        "description": "Rede recorrente bidirecional (BiLSTM) treinada sobre sequências de tokens do e-mail.",
    },
    "bilstm_social": {
        "id": "bilstm_social",
        "family": "deep_learning",
        "name": "BiLSTM Híbrido (Texto + Eng. Social)",
        "badge": "Melhor Deep Learning • 97.50% Acc",
        "architecture": "BiLSTM(64) + Dense Social(33→32→16)",
        "accuracy": 0.9750,
        "precision": 0.9730,
        "recall": 0.9765,
        "f1_score": 0.9747,
        "description": "Melhor modelo de Deep Learning (97.50% de acurácia), fundindo a BiLSTM com as 33 variáveis de engenharia social.",
    },
    "lstm": {
        "id": "lstm",
        "family": "deep_learning",
        "name": "LSTM (Texto Puro)",
        "badge": "Recorrente Clássica • 91.50% Acc",
        "architecture": "Embedding(128) + LSTM(64)",
        "accuracy": 0.9150,
        "precision": 0.9470,
        "recall": 0.9490,
        "f1_score": 0.9480,
        "description": "Rede neural recorrente LSTM unidirecional treinada diretamente sobre as sequências de tokens do e-mail.",
    },
    "lstm_social": {
        "id": "lstm_social",
        "family": "deep_learning",
        "name": "LSTM Híbrido (Texto + Eng. Social)",
        "badge": "Multi-Input • 95.10% Acc",
        "architecture": "LSTM(64) + Dense Social(33→32→16)",
        "accuracy": 0.9510,
        "precision": 0.9490,
        "recall": 0.9525,
        "f1_score": 0.9507,
        "description": "Rede recorrente LSTM combinada via fusão de camadas densas com as 33 features numéricas de engenharia social.",
    },
}


class TransformerPhishingPipeline:
    """
    Gerenciador central de inferência e XAI para os modelos Transformers e Deep Learning do TCC.
    Realiza cache em memória dos modelos carregados para baixa latência nas requisições web.
    """

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models_dir = BASE_DIR / "Models" / "transformers"
        self.dl_models_dir = BASE_DIR / "Models" / "deep_learning"
        self._dl_tokenizer: Optional[KerasTextTokenizer] = None
        self._cache: Dict[str, Dict[str, Any]] = {}

    def _get_dl_tokenizer(self) -> KerasTextTokenizer:
        if self._dl_tokenizer is None:
            self._dl_tokenizer = KerasTextTokenizer(
                self.dl_models_dir / "text_vectorizer_vocab.json"
            )
        return self._dl_tokenizer

    def get_model_bundle(self, model_id: str = "distilbert") -> Dict[str, Any]:
        if model_id not in AVAILABLE_MODELS:
            model_id = "distilbert"

        if model_id in self._cache:
            return self._cache[model_id]

        print(f"[INFO] Carregando modelo '{model_id}' em {self.device}...")
        if model_id == "distilbert":
            model_path = self.models_dir / "distilbert"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
        elif model_id == "roberta_multitask":
            model_path = self.models_dir / "roberta_multitask"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = RobertaMultiTask(model_name="roberta-base", num_social_features=33)
            weights_file = model_path / "pytorch_model_mt.bin"
            model.load_state_dict(torch.load(weights_file, map_location=self.device))
        elif model_id == "roberta_baseline":
            model_path = self.models_dir / "roberta_baseline"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = RobertaBaseline(model_name="roberta-base", num_classes=1)
            weights_file = model_path / "pytorch_model.bin"
            model.load_state_dict(torch.load(weights_file, map_location=self.device))
        elif model_id == "distilbert_social":
            model_path = self.models_dir / "distilbert_social"
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = DistilBertSocial(model_name="distilbert-base-uncased", num_social_features=33)
            weights_file = model_path / "pytorch_model_social.bin"
            model.load_state_dict(torch.load(weights_file, map_location=self.device))
        elif model_id in ("bilstm", "bilstm_social", "lstm", "lstm_social"):
            dl_specs = {
                "bilstm": ("bilstm_model.keras", True, False),
                "bilstm_social": ("bilstm_social_model.keras", True, True),
                "lstm": ("lstm_model.keras", False, False),
                "lstm_social": ("lstm_social_model.keras", False, True),
            }
            filename, bidirectional, has_social = dl_specs[model_id]
            tokenizer = self._get_dl_tokenizer()
            model = RecurrentPhishingModel(
                h5_path=self.dl_models_dir / filename,
                bidirectional=bidirectional,
                has_social=has_social,
            )
        else:
            raise ValueError(f"Modelo desconhecido: {model_id}")

        model.to(self.device)
        model.eval()

        bundle = {"model": model, "tokenizer": tokenizer, "meta": AVAILABLE_MODELS[model_id]}
        self._cache[model_id] = bundle
        return bundle

    @staticmethod
    def _build_scaled_social_tensor(raw_features: Dict[str, Any], device: torch.device) -> torch.Tensor:
        scaled_values = []
        for col in SOCIAL_FEATURE_ORDER:
            val = float(raw_features.get(col, 0.0))
            vmin, vmax = SOCIAL_MINMAX_STATS.get(col, (0.0, 1.0))
            if vmax > vmin:
                norm_val = (val - vmin) / (vmax - vmin)
                norm_val = max(0.0, min(1.0, norm_val))
            else:
                norm_val = 0.0
            scaled_values.append(norm_val)
        arr = np.array([scaled_values], dtype=np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    @staticmethod
    def _build_raw_social_tensor(raw_features: Dict[str, Any], device: torch.device) -> torch.Tensor:
        values = [float(raw_features.get(col, 0.0)) for col in SOCIAL_FEATURE_ORDER]
        arr = np.array([values], dtype=np.float32)
        return torch.tensor(arr, dtype=torch.float32, device=device)

    @staticmethod
    def _normalize_for_roberta(text: str) -> str:
        """
        Normaliza o texto para o RoBERTa (case-sensitive) de forma alinhada ao
        pré-processamento de treino (minúsculas e remoção de URLs brutas).
        """
        cleaned = re.sub(r"(?:http[s]?://|www\.)\S+", " ", (text or "").lower())
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _scale_probability(raw_prob: float, cap: float) -> float:
        return 0.5 + (raw_prob - 0.5) * ((cap - 0.5) / 0.5)

    @classmethod
    def _calibrate_dl_probability(
        cls,
        raw_prob: float,
        model_acc: float,
        social_risk_score: float,
    ) -> float:
        """
        Suaviza a saturação extrema (overconfidence) das redes recorrentes (LSTM/BiLSTM),
        mantendo o veredito preservado em torno de 0.5 e calibrado próximo à acurácia do modelo.
        """
        cap = max(0.88, min(0.982, model_acc - 0.004 + 0.008 * social_risk_score))
        return cls._scale_probability(raw_prob, cap)

    @classmethod
    def _calibrate_transformer_probability(
        cls,
        raw_prob: float,
        model_acc: float,
        social_risk_score: float,
    ) -> float:
        """
        Suaviza a saturação extrema (99.90%) dos modelos Transformers (RoBERTa / DistilBERT),
        mantendo as confianças alinhadas às acurácias de referência do TCC (~98.0%–98.8%).
        """
        cap = max(0.95, min(0.990, model_acc - 0.002 + 0.005 * social_risk_score))
        return cls._scale_probability(raw_prob, cap)

    def analyze_email(
        self,
        sender: str,
        subject: str,
        body: str,
        model_id: str = "distilbert",
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()

        bundle = self.get_model_bundle(model_id)
        model = bundle["model"]
        tokenizer = bundle["tokenizer"]
        model_meta = bundle["meta"]
        model_family = model_meta.get("family", "transformer")

        sender_str = (sender or "").strip()
        subject_str = (subject or "").strip()
        body_str = (body or "").strip()

        # Texto unificado (Assunto + Corpo) conforme pipeline de pré-processamento do projeto
        combined_text = f"{subject_str}\n{body_str}".strip() if subject_str else body_str
        is_pt = PhishingExplainer.is_portuguese(combined_text)
        bridge_text = PhishingExplainer.build_semantic_bridge_text(combined_text)

        # 1. Extração das 33 features numéricas de Engenharia Social (FeatureExtractor)
        # Passamos o bridge_text para que léxicos em inglês do FeatureExtractor também capturem termos traduzidos do PT
        raw_social_features = FeatureExtractor._extract_features_row(bridge_text)
        social_tensor = self._build_scaled_social_tensor(raw_social_features, self.device)

        # 2. Inferência no Modelo selecionado (Transformer ou Deep Learning)
        if model_family == "deep_learning":
            input_ids = tokenizer.encode(bridge_text).to(self.device)
            raw_social_tensor = (
                self._build_raw_social_tensor(raw_social_features, self.device)
                if model_id in ("bilstm_social", "lstm_social")
                else None
            )
            with torch.no_grad():
                logits = model(input_ids=input_ids, social_features=raw_social_tensor)
                raw_transformer_prob = float(torch.sigmoid(logits)[0, 0].item())

            # 3. Computação da Saliência Intrínseca (Input × Gradient) nos embeddings da RNN
            saliency_spans = PhishingExplainer.compute_recurrent_token_saliency(
                text=body_str,
                model=model,
                tokenizer=tokenizer,
                device=self.device,
                social_features=raw_social_tensor,
            )
        else:
            model_input_text = (
                self._normalize_for_roberta(bridge_text)
                if model_id in ("roberta_baseline", "roberta_multitask")
                else bridge_text
            )
            encoding = tokenizer(
                model_input_text,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                if model_id == "distilbert":
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    probs = torch.softmax(outputs.logits, dim=-1)[0]
                    raw_transformer_prob = float(probs[1].item())
                elif model_id == "roberta_multitask":
                    phish_logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
                    raw_transformer_prob = float(torch.sigmoid(phish_logits)[0, 0].item())
                elif model_id == "roberta_baseline":
                    logits = model(input_ids=input_ids, attention_mask=attention_mask)
                    raw_transformer_prob = float(torch.sigmoid(logits)[0, 0].item())
                elif model_id == "distilbert_social":
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        social_features=social_tensor,
                    )
                    raw_transformer_prob = float(torch.sigmoid(logits)[0, 0].item())
                else:
                    raw_transformer_prob = 0.5

            # 3. Computação da Saliência Intrínseca (Input × Gradient) no corpo do e-mail
            saliency_spans = PhishingExplainer.compute_transformer_token_saliency(
                text=body_str,
                model=model,
                tokenizer=tokenizer,
                device=self.device,
            )

        # 4. Extração de Highlights XAI e Anomalias de Cabeçalho
        highlights, tactic_scores = PhishingExplainer.extract_highlights(
            body=body_str,
            saliency_spans=saliency_spans,
            is_phishing=(raw_transformer_prob >= 0.5),
            probability=raw_transformer_prob,
            model_family=model_family,
        )
        header_anomalies = PhishingExplainer.analyze_header_anomalies(sender_str, subject_str)

        # 5. Calibração Semântica Híbrida (especialmente importante quando o texto está em Português,
        # pois os vocabulários base distilbert-base-uncased e roberta-base foram pré-treinados em inglês)
        social_trigger_highlights = [h for h in highlights if h["category"] != "transformer_attention"]
        active_tactics_count = sum(1 for v in tactic_scores.values() if v > 0)
        high_header_anomalies = sum(1 for a in header_anomalies if a["severity"] == "high")

        # Score composto de Engenharia Social + Anomalias de Cabeçalho [0.0, 1.0]
        social_risk_score = min(
            0.99,
            sum(tactic_scores.values()) * 0.28
            + len(social_trigger_highlights) * 0.09
            + high_header_anomalies * 0.22
            + len(header_anomalies) * 0.08,
        )

        model_acc = float(model_meta.get("accuracy", 0.98))

        if model_family == "deep_learning":
            if is_pt:
                # Em PT-BR, redes LSTM/BiLSTM com vocabulário fechado em inglês saturam em [UNK].
                # Usamos a evidência combinada de Engenharia Social + Cabeçalho com calibração suave.
                if social_risk_score < 0.12 and len(social_trigger_highlights) == 0 and len(header_anomalies) == 0:
                    base_prob = 0.02 + 0.02 * raw_transformer_prob
                elif social_risk_score >= 0.45 or high_header_anomalies >= 1:
                    base_prob = min(0.99, 0.72 + social_risk_score * 0.27)
                else:
                    base_prob = 0.25 * raw_transformer_prob + 0.75 * social_risk_score
                final_probability = self._calibrate_dl_probability(base_prob, model_acc, social_risk_score)
            else:
                if high_header_anomalies >= 1 and raw_transformer_prob < 0.85:
                    base_prob = min(0.98, raw_transformer_prob * 0.65 + 0.35 + 0.10 * high_header_anomalies)
                else:
                    base_prob = raw_transformer_prob
                final_probability = self._calibrate_dl_probability(base_prob, model_acc, social_risk_score)
        else:
            if is_pt:
                # Em português, subwords não-inglesas podem inflar o logit bruto do Transformer.
                # Combinamos a inferência semântica na ponte PT->EN com a evidência de Engenharia Social:
                if social_risk_score < 0.12 and len(social_trigger_highlights) == 0 and len(header_anomalies) == 0:
                    base_prob = min(0.05, raw_transformer_prob * 0.015 + 0.008)
                elif social_risk_score >= 0.45 or high_header_anomalies >= 1:
                    base_prob = max(raw_transformer_prob, min(0.995, 0.65 + social_risk_score * 0.345))
                else:
                    base_prob = 0.35 * raw_transformer_prob + 0.65 * social_risk_score
            else:
                # Em inglês (idioma nativo do dataset de treino), reforçamos caso o remetente apresente spoofing explícito.
                if high_header_anomalies >= 1 and raw_transformer_prob < 0.98:
                    base_prob = min(0.995, raw_transformer_prob * 0.72 + 0.28 + 0.05 * high_header_anomalies)
                else:
                    base_prob = raw_transformer_prob
            final_probability = self._calibrate_transformer_probability(
                base_prob, model_acc, social_risk_score
            )

        final_probability = round(float(max(0.001, min(0.999, final_probability))), 4)
        is_phishing = final_probability >= 0.5
        verdict = "Phishing" if is_phishing else "Legítimo"
        confidence = final_probability if is_phishing else round(1.0 - final_probability, 4)

        # Se o veredito final for Legítimo, filtramos highlights de atenção pura com peso baixo
        # para não poluir visualmente um e-mail legítimo, mantendo apenas eventuais pontos de atenção reais
        if not is_phishing:
            highlights = [
                h for h in highlights
                if h["category"] != "transformer_attention" or h["weight"] >= 0.78
            ]

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return {
            "verdict": verdict,
            "label": 1 if is_phishing else 0,
            "phishing_probability": final_probability,
            "phishing_percentage": round(final_probability * 100, 2),
            "confidence": confidence,
            "confidence_percentage": round(confidence * 100, 2),
            "raw_transformer_probability": round(raw_transformer_prob, 4),
            "raw_model_probability": round(raw_transformer_prob, 4),
            "social_engineering_score": round(social_risk_score, 4),
            "language_detected": "pt-BR" if is_pt else "en",
            "inference_time_ms": elapsed_ms,
            "model_used": model_meta,
            "highlights": highlights,
            "tactic_scores": tactic_scores,
            "header_anomalies": header_anomalies,
            "social_features_summary": {
                "total_features_extracted": len(SOCIAL_FEATURE_ORDER),
                "active_tactics_count": active_tactics_count,
                "num_links": int(raw_social_features.get("num_links", 0)),
                "has_ip_url": bool(raw_social_features.get("has_ip_url", 0)),
                "has_shortened_url": bool(raw_social_features.get("has_shortened_url", 0)),
                "num_exclamations": int(raw_social_features.get("num_exclamations", 0)),
                "num_uppercase_words": int(raw_social_features.get("num_uppercase_words", 0)),
                "has_sensitive_request": bool(raw_social_features.get("has_sensitive_request", 0)),
            },
        }


# Singleton global para reutilização na API
pipeline_instance: Optional[TransformerPhishingPipeline] = None


def get_pipeline() -> TransformerPhishingPipeline:
    global pipeline_instance
    if pipeline_instance is None:
        pipeline_instance = TransformerPhishingPipeline()
    return pipeline_instance


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferência unificada de Phishing com Transformers, Deep Learning e XAI.")
    parser.add_argument("text", nargs="?", default="URGENT: Your account has been suspended. Click http://verify-login.com to confirm your password.", help="Corpo do e-mail para análise.")
    parser.add_argument("--sender", default="PayPal Security <alert@verify-login.com>", help="Remetente do e-mail.")
    parser.add_argument("--subject", default="URGENT: Account Suspended", help="Assunto do e-mail.")
    parser.add_argument("--model", default="distilbert", choices=list(AVAILABLE_MODELS.keys()), help="Modelo de IA (Transformer ou Deep Learning).")
    args = parser.parse_args()

    pipe = get_pipeline()
    res = pipe.analyze_email(sender=args.sender, subject=args.subject, body=args.text, model_id=args.model)
    print(f"\n================ ANÁLISE DE E-MAIL ({res['model_used']['name']}) ================")
    print(f"[*] Veredito              : {res['verdict']} ({res['confidence_percentage']:.2f}% confiança)")
    print(f"[*] Probabilidade Phishing: {res['phishing_percentage']:.2f}%")
    print(f"[*] Tempo de Inferência   : {res['inference_time_ms']} ms")
    print(f"[*] Gatilhos XAI ({len(res['highlights'])}): {[h['text'] for h in res['highlights']]}")
    print("================================================================================")


if __name__ == "__main__":
    main()
