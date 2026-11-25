from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch


class PhishingExplainer:
    """
    Motor de Explainable AI (XAI) Híbrido para Detecção de Phishing.
    Combina:
      1. Saliência Intrínseca do Transformer (Input × Gradient + Self-Attention no token [CLS])
      2. Mapeamento Léxico e Estrutural de Gatilhos de Engenharia Social (Bilingue EN / PT-BR)
      3. Análise de Anomalias de Cabeçalho (Remetente / Spoofing e Assunto)
    """

    CATEGORY_METADATA: Dict[str, Dict[str, str]] = {
        "urgency": {
            "label": "Urgência / Pressão Temporal",
            "mitre": "T1659 — Content Injection with Urgency Pressure",
            "color": "amber",
            "description": "Pressiona a vítima a agir rapidamente sem verificar a autenticidade da mensagem.",
        },
        "fear": {
            "label": "Medo / Coerção / Ameaça",
            "mitre": "T1566.001 — Spearphishing / Fear-based Coercion",
            "color": "red",
            "description": "Induz pânico relatando bloqueios, suspensões, invasões ou penalidades iminentes.",
        },
        "authority": {
            "label": "Autoridade / Impersonação",
            "mitre": "T1534 — Authority & Brand Impersonation",
            "color": "purple",
            "description": "Simula comunicação oficial de bancos, big techs, órgãos governamentais ou suporte de TI.",
        },
        "action": {
            "label": "Indução à Ação (Call-to-Action)",
            "mitre": "T1566.002 — Spearphishing Link / Action Trigger",
            "color": "orange",
            "description": "Direciona o usuário a clicar em links externos, baixar anexos ou autenticar-se.",
        },
        "reward": {
            "label": "Recompensa / Benefício (Isca)",
            "mitre": "T1598 — Phishing via Reward Luring",
            "color": "emerald",
            "description": "Atrai a vítima com promessas de prêmios, reembolsos, bônus ou valores a receber.",
        },
        "sensitive": {
            "label": "Coleta de Dados Sensíveis",
            "mitre": "T1598.003 — Spearphishing for Credentials",
            "color": "rose",
            "description": "Solicita direta ou indiretamente credenciais, senhas, dados bancários, cartões ou tokens.",
        },
        "suspicious_url": {
            "label": "URL / Domínio Suspeito",
            "mitre": "T1566.002 — Malicious / Lookalike Link",
            "color": "fuchsia",
            "description": "Hiperlink externo, endereço IP direto, encurtador de URL ou domínio com padrão de phishing.",
        },
        "transformer_attention": {
            "label": "Atenção / Saliência Neural (XAI)",
            "mitre": "XAI — Input×Gradient Saliency",
            "color": "sky",
            "description": "Token com alta contribuição nos gradientes de entrada do modelo neural (Transformer ou LSTM/BiLSTM) para a predição.",
        },
    }

    # Léxicos bilíngues (Inglês + Português) alinhados ao FeatureExtractor do projeto
    TRIGGERS: Dict[str, List[str]] = {
        "urgency": [
            "urgent", "immediately", "right now", "asap", "action required", "immediate action",
            "deadline", "expires today", "expiring soon", "within 24 hours", "within 48 hours",
            "final notice", "last warning", "time sensitive", "do not ignore", "act now",
            "urgente", "imediatamente", "agora mesmo", "ação necessária", "ação imediata",
            "prazo final", "expira hoje", "expira em", "em até 24 horas", "em 24 horas",
            "último aviso", "notificação final", "não ignore", "regularize já", "bloqueio imediato",
        ],
        "fear": [
            "suspended", "blocked", "restricted", "compromised", "unauthorized", "unusual activity",
            "security alert", "suspicious activity", "locked", "terminated", "deactivated",
            "breach", "fraudulent", "illegal", "penalty", "legal action",
            "suspensa", "suspenso", "bloqueada", "bloqueado", "restrita", "restrito",
            "comprometida", "acesso não autorizado", "atividade suspeita", "atividade incomum",
            "alerta de segurança", "cancelada", "desativada", "fraude detectada", "multa",
            "irregularidade", "pendência financeira", "cpf cancelado", "acesso revogado",
        ],
        "authority": [
            "bank", "paypal", "security team", "support team", "customer support", "helpdesk",
            "microsoft", "google", "apple", "amazon", "netflix", "it department", "system administrator",
            "official notice", "compliance", "internal revenue", "irs", "billing department",
            "banco", "equipe de segurança", "central de segurança", "suporte técnico", "suporte ao cliente",
            "receita federal", "correios", "nubank", "itaú", "itau", "bradesco", "santander",
            "banco do brasil", "caixa econômica", "gov.br", "departamento de ti", "administrador do sistema",
        ],
        "action": [
            "click here", "click below", "click the link", "verify your account", "verify now",
            "login", "log in", "sign in", "confirm your identity", "confirm your account",
            "update your information", "update payment", "restore access", "validate", "unlock",
            "clique aqui", "clique no link", "acesse o link", "verifique sua conta", "verificar agora",
            "faça login", "confirme sua identidade", "confirme seus dados", "confirmar cadastro",
            "atualize seus dados", "atualizar cadastro", "restaurar acesso", "validar", "desbloquear",
            "regularizar", "baixe o anexo",
        ],
        "reward": [
            "you have won", "winner", "congratulations", "prize", "free gift", "bonus",
            "reward", "cashback", "refund available", "tax refund", "claim your", "million dollars",
            "lottery", "exclusive offer", "selected lucky",
            "você ganhou", "ganhador", "parabéns", "prêmio", "brinde grátis", "bônus",
            "recompensa", "reembolso disponível", "restituição", "resgate seu", "valores a receber",
            "pix disponível", "sorteio", "oferta exclusiva", "contemplado",
        ],
        "sensitive": [
            "password", "credit card", "debit card", "bank details", "ssn", "social security",
            "pin number", "cvv", "security code", "credentials", "billing address", "one-time code",
            "banking password", "private key", "seed phrase",
            "senha", "cartão de crédito", "dados bancários", "número do cartão", "cpf",
            "chave pix", "código de segurança", "credenciais", "token de segurança", "fatura",
            "senha de acesso", "dados cadastrais", "código verificador",
        ],
    }

    PORTUGUESE_INDICATORS = {
        "não", "para", "você", "sua", "seu", "conta", "senha", "clique", "aqui",
        "reunião", "olá", "prezado", "prezada", "atenciosamente", "equipe", "anexo",
        "segurança", "atualização", "banco", "cartão", "dados", "urgente", "bloqueada",
        "bloqueado", "acesso", "relatório", "projeto", "semana", "obrigado", "favor",
    }

    # Ponte semântica PT -> EN para que modelos pré-treinados em inglês (distilbert-base-uncased / roberta-base)
    # mantenham compreensão semântica fiel caso o usuário insira textos em português na demonstração
    PT_TO_EN_GLOSSARY: List[Tuple[str, str]] = [
        (r"\burgente\b", "urgent"),
        (r"\bimediatamente\b", "immediately"),
        (r"\bação necessária\b", "action required"),
        (r"\búltimo aviso\b", "final notice"),
        (r"\bsua conta\b", "your account"),
        (r"\bconta bancária\b", "bank account"),
        (r"\bfoi suspensa\b", "has been suspended"),
        (r"\bsuspensa\b", "suspended"),
        (r"\bfoi bloqueada\b", "has been blocked"),
        (r"\bbloqueada\b", "blocked"),
        (r"\bbloqueado\b", "blocked"),
        (r"\brestrita\b", "restricted"),
        (r"\batividade suspeita\b", "suspicious activity"),
        (r"\bacesso não autorizado\b", "unauthorized access"),
        (r"\balerta de segurança\b", "security alert"),
        (r"\bclique aqui\b", "click here"),
        (r"\bclique no link\b", "click the link"),
        (r"\bacesse o link\b", "click the link"),
        (r"\bverifique\b", "verify"),
        (r"\bverificar\b", "verify"),
        (r"\bconfirme\b", "confirm"),
        (r"\bconfirmar\b", "confirm"),
        (r"\batualize\b", "update"),
        (r"\batualizar\b", "update"),
        (r"\bdesbloquear\b", "unlock"),
        (r"\bregularizar\b", "verify and update"),
        (r"\bsenha\b", "password"),
        (r"\bcartão de crédito\b", "credit card"),
        (r"\bdados bancários\b", "bank details"),
        (r"\bcredenciais\b", "credentials"),
        (r"\bvocê ganhou\b", "you won"),
        (r"\bprêmio\b", "prize"),
        (r"\breembolso\b", "refund"),
        (r"\bgrátis\b", "free"),
        (r"\bparabéns\b", "congratulations"),
        (r"\bolá\b", "hello"),
        (r"\bprezado\b", "dear"),
        (r"\bprezada\b", "dear"),
        (r"\bequipe\b", "team"),
        (r"\breunião\b", "meeting"),
        (r"\banexo\b", "attached"),
        (r"\brelatório\b", "report"),
        (r"\bprojeto\b", "project"),
        (r"\bcronograma\b", "schedule"),
        (r"\bapresentação\b", "presentation"),
        (r"\batenciosamente\b", "best regards"),
        (r"\bobrigado\b", "thank you"),
        (r"\bobrigada\b", "thank you"),
        (r"\bprofessor\b", "professor"),
        (r"\bdocumento\b", "document"),
        (r"\bplanilha\b", "spreadsheet"),
        (r"\bsemana\b", "week"),
        (r"\bamanhã\b", "tomorrow"),
        (r"\bontem\b", "yesterday"),
    ]

    @classmethod
    def is_portuguese(cls, text: str) -> bool:
        words = set(re.findall(r"[a-záàâãéêíóôõúç]+", text.lower()))
        matches = words.intersection(cls.PORTUGUESE_INDICATORS)
        has_pt_chars = bool(re.search(r"[ãõçáéíóúâêô]", text.lower()))
        return len(matches) >= 2 or (len(matches) >= 1 and has_pt_chars)

    @classmethod
    def build_semantic_bridge_text(cls, text: str) -> str:
        """
        Se o texto estiver em português, gera uma representação enriquecida em inglês
        para que o encoder Transformer (treinado no corpus em inglês) processe a semântica real.
        """
        if not cls.is_portuguese(text):
            return text
        translated = text
        for pattern, replacement in cls.PT_TO_EN_GLOSSARY:
            translated = re.sub(pattern, replacement, translated, flags=re.IGNORECASE)
        return translated

    @classmethod
    def compute_transformer_token_saliency(
        cls,
        text: str,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        max_length: int = 256,
    ) -> List[Dict[str, Any]]:
        """
        Calcula a saliência de cada palavra usando Input × Gradient nos embeddings do Transformer.
        Retorna uma lista de spans com (start, end, word, score).
        """
        if not text or not text.strip():
            return []

        try:
            encoding = tokenizer(
                text,
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation=True,
                max_length=max_length,
            )
        except Exception:
            return []

        if "offset_mapping" not in encoding:
            return []

        offsets = encoding.pop("offset_mapping")[0].tolist()
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        # Localiza a camada de embeddings de entrada em arquiteturas HF padrão ou customizadas
        embed_layer = None
        if hasattr(model, "get_input_embeddings"):
            embed_layer = model.get_input_embeddings()
        elif hasattr(model, "distilbert") and hasattr(model.distilbert, "get_input_embeddings"):
            embed_layer = model.distilbert.get_input_embeddings()
        elif hasattr(model, "roberta") and hasattr(model.roberta, "get_input_embeddings"):
            embed_layer = model.roberta.get_input_embeddings()
        elif hasattr(model, "bert") and hasattr(model.bert, "get_input_embeddings"):
            embed_layer = model.bert.get_input_embeddings()

        if embed_layer is None:
            return []

        model.zero_grad()
        embeds = embed_layer(input_ids).detach().requires_grad_(True)

        try:
            if hasattr(model, "get_input_embeddings"):
                outputs = model(inputs_embeds=embeds, attention_mask=attention_mask)
                logits = outputs.logits
                target_logit = logits[0, 1] if logits.shape[-1] > 1 else logits[0, 0]
            elif hasattr(model, "roberta") and hasattr(model, "phishing_classifier"):
                out = model.roberta(inputs_embeds=embeds, attention_mask=attention_mask)
                target_logit = model.phishing_classifier(out.pooler_output)[0, 0]
            elif hasattr(model, "roberta") and hasattr(model, "classifier"):
                out = model.roberta(inputs_embeds=embeds, attention_mask=attention_mask)
                target_logit = model.classifier(out.pooler_output)[0, 0]
            elif hasattr(model, "distilbert") and hasattr(model, "classifier"):
                out = model.distilbert(inputs_embeds=embeds, attention_mask=attention_mask)
                cls_rep = out.last_hidden_state[:, 0, :]
                text_weight = model.classifier.weight[:, : cls_rep.shape[-1]]
                target_logit = torch.matmul(cls_rep, text_weight.t())[0, 0]
            else:
                return []

            target_logit.backward()
            grad = embeds.grad[0]
            # Norma L2 de (Gradiente × Embedding) por token
            token_scores = (grad * embeds[0]).norm(dim=-1).detach().cpu().numpy()
        except Exception:
            return []

        # Agrupa subwords em palavras inteiras do texto original usando regex de palavras
        word_spans: List[Dict[str, Any]] = []
        for match in re.finditer(r"\S+", text):
            w_start, w_end = match.start(), match.end()
            w_text = match.group(0)
            clean_w = re.sub(r"^[^\w]+|[^\w]+$", "", w_text)
            if len(clean_w) < 3:
                continue

            overlapping_scores = [
                float(token_scores[i])
                for i, (t_start, t_end) in enumerate(offsets)
                if t_end > t_start and not (t_end <= w_start or t_start >= w_end)
            ]
            if overlapping_scores:
                word_spans.append({
                    "start": w_start,
                    "end": w_end,
                    "text": w_text,
                    "raw_score": float(max(overlapping_scores)),
                })

        if not word_spans:
            return []

        max_sc = max(s["raw_score"] for s in word_spans) or 1.0
        min_sc = min(s["raw_score"] for s in word_spans)
        denom = (max_sc - min_sc) if max_sc > min_sc else 1.0

        for s in word_spans:
            s["score"] = round((s["raw_score"] - min_sc) / denom, 4)

        return word_spans

    @classmethod
    def compute_recurrent_token_saliency(
        cls,
        text: str,
        model: torch.nn.Module,
        tokenizer: Any,
        device: torch.device,
        social_features: Optional[torch.Tensor] = None,
    ) -> List[Dict[str, Any]]:
        """
        Calcula a saliência de cada palavra usando Input × Gradient nos embeddings
        das arquiteturas recorrentes (LSTM / BiLSTM).
        """
        if not text or not text.strip():
            return []

        try:
            input_ids, token_spans = tokenizer.encode_with_spans(text)
        except Exception:
            return []

        if not token_spans:
            return []

        lengths = torch.tensor([len(token_spans)], dtype=torch.long)
        input_ids = input_ids.to(device)

        model.zero_grad()
        embeds = model.embedding(input_ids).detach().requires_grad_(True)

        try:
            with torch.backends.cudnn.flags(enabled=False):
                logits = model(
                    inputs_embeds=embeds,
                    lengths=lengths,
                    social_features=social_features,
                )
                target_logit = logits[0, 0]
                target_logit.backward()

            grad = embeds.grad[0]
            token_scores = (grad * embeds[0]).norm(dim=-1).detach().cpu().numpy()
        except Exception:
            return []

        word_spans: List[Dict[str, Any]] = []
        for pos_idx, w_start, w_end, w_text in token_spans:
            clean_w = re.sub(r"^[^\w]+|[^\w]+$", "", w_text)
            if len(clean_w) < 3:
                continue
            word_spans.append({
                "start": w_start,
                "end": w_end,
                "text": w_text,
                "raw_score": float(token_scores[pos_idx]),
            })

        if not word_spans:
            return []

        max_sc = max(s["raw_score"] for s in word_spans) or 1.0
        min_sc = min(s["raw_score"] for s in word_spans)
        denom = (max_sc - min_sc) if max_sc > min_sc else 1.0

        for s in word_spans:
            s["score"] = round((s["raw_score"] - min_sc) / denom, 4)

        return word_spans

    @classmethod
    def extract_highlights(
        cls,
        body: str,
        saliency_spans: Optional[List[Dict[str, Any]]] = None,
        is_phishing: bool = True,
        probability: float = 0.5,
        model_family: str = "transformer",
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """
        Identifica todas as palavras, expressões, URLs e tokens de alta saliência no corpo do e-mail,
        resolvendo sobreposições e retornando offsets exatos para o highlight visual de XAI.
        """
        candidates: List[Dict[str, Any]] = []
        tactic_scores: Dict[str, float] = {k: 0.0 for k in cls.CATEGORY_METADATA.keys() if k != "transformer_attention"}

        # 1. Detectar URLs, IPs e domínios suspeitos no corpo
        url_pattern = re.compile(
            r"(?:https?://[^\s<>\"']+|www\.[^\s<>\"']+|\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|is\.gd)/[^\s<>\"']+|\b[a-z0-9-]+-(?:verify|login|secure|account|update|auth|bank|seguranca|verifica)[a-z0-9-]*\.(?:com|net|org|info|xyz|top|br|ru|tk)(?:/[^\s<>\"']*)?)",
            re.IGNORECASE,
        )
        for m in url_pattern.finditer(body):
            url_str = m.group(0).rstrip(".,;!)")
            end_pos = m.start() + len(url_str)
            is_http = url_str.lower().startswith("http://")
            has_ip = bool(re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", url_str))
            is_short = bool(re.search(r"bit\.ly|tinyurl|t\.co|goo\.gl|is\.gd", url_str.lower()))
            weight = 0.96 if (is_http or has_ip or is_short) else 0.85
            reason_parts = ["Link externo detectado no corpo do e-mail"]
            if is_http:
                reason_parts.append("protocolo HTTP sem criptografia TLS")
            if has_ip:
                reason_parts.append("endereço IP direto em vez de domínio certificado")
            if is_short:
                reason_parts.append("uso de encurtador de URL para ocultar destino")

            candidates.append({
                "start": m.start(),
                "end": end_pos,
                "text": body[m.start():end_pos],
                "category": "suspicious_url",
                "label": cls.CATEGORY_METADATA["suspicious_url"]["label"],
                "mitre": cls.CATEGORY_METADATA["suspicious_url"]["mitre"],
                "weight": weight,
                "reason": " • ".join(reason_parts),
            })
            tactic_scores["suspicious_url"] = min(1.0, tactic_scores["suspicious_url"] + 0.45)

        # 2. Detectar gatilhos de Engenharia Social (Léxicos Bilíngues)
        base_weights = {
            "sensitive": 0.92,
            "fear": 0.88,
            "urgency": 0.85,
            "action": 0.80,
            "reward": 0.82,
            "authority": 0.72,
        }
        for category, phrases in cls.TRIGGERS.items():
            # Ordena frases maiores primeiro para priorizar match de expressões completas
            sorted_phrases = sorted(phrases, key=len, reverse=True)
            for phrase in sorted_phrases:
                pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
                for m in pattern.finditer(body):
                    matched_text = body[m.start():m.end()]
                    w = base_weights.get(category, 0.75)
                    if matched_text.isupper() and len(matched_text) > 2:
                        w = min(0.99, w + 0.07)
                    meta = cls.CATEGORY_METADATA[category]
                    candidates.append({
                        "start": m.start(),
                        "end": m.end(),
                        "text": matched_text,
                        "category": category,
                        "label": meta["label"],
                        "mitre": meta["mitre"],
                        "weight": round(w, 3),
                        "reason": f"{meta['label']}: {meta['description']} ({meta['mitre']})",
                    })
                    tactic_scores[category] = min(1.0, tactic_scores[category] + 0.35)

        # 3. Integrar Saliência Intrínseca do Transformer (Input × Gradient)
        saliency_map: Dict[Tuple[int, int], float] = {}
        if saliency_spans:
            for sp in saliency_spans:
                saliency_map[(sp["start"], sp["end"])] = sp["score"]

            # Impulsiona o peso dos gatilhos que também tiveram alta atenção no Transformer
            for cand in candidates:
                for (s_start, s_end), s_score in saliency_map.items():
                    if not (s_end <= cand["start"] or s_start >= cand["end"]):
                        cand["weight"] = round(min(0.99, cand["weight"] * 0.75 + s_score * 0.35), 3)
                        cand["transformer_saliency"] = round(s_score, 3)

            # Adiciona os top tokens de atenção pura do Transformer que não estão nos léxicos fixos
            stopwords_ignore = {
                "the", "and", "for", "that", "this", "with", "from", "your", "have", "been",
                "are", "was", "were", "will", "would", "please", "dear", "hello", "para",
                "com", "que", "uma", "por", "dos", "das", "nos", "nas", "foi", "são", "pelo",
                "pela", "este", "esta", "isso", "como", "mais", "mas", "seu", "sua", "seus",
            }
            top_saliency = sorted(saliency_spans, key=lambda x: x["score"], reverse=True)
            added_attn = 0
            threshold = 0.62 if is_phishing else 0.75
            for sp in top_saliency:
                if added_attn >= 6:
                    break
                if sp["score"] < threshold:
                    continue
                clean_token = re.sub(r"[^\w]", "", sp["text"]).lower()
                if len(clean_token) < 4 or clean_token in stopwords_ignore:
                    continue
                meta = cls.CATEGORY_METADATA["transformer_attention"]
                layer_desc = (
                    "nos embeddings da rede recorrente (LSTM/BiLSTM)"
                    if model_family == "deep_learning"
                    else "nas camadas de atenção do Transformer"
                )
                candidates.append({
                    "start": sp["start"],
                    "end": sp["end"],
                    "text": sp["text"],
                    "category": "transformer_attention",
                    "label": meta["label"],
                    "mitre": meta["mitre"],
                    "weight": round(float(sp["score"]) * 0.85, 3),
                    "transformer_saliency": round(float(sp["score"]), 3),
                    "reason": f"Alta atribuição de gradiente (score={sp['score']:.2f}) {layer_desc}.",
                })
                added_attn += 1

        # 4. Resolver sobreposições de spans (priorizando maior peso e maior comprimento)
        candidates.sort(key=lambda x: (-x["weight"], -(x["end"] - x["start"]), x["start"]))
        selected: List[Dict[str, Any]] = []
        occupied = np.zeros(len(body) + 1, dtype=bool)

        for cand in candidates:
            s, e = cand["start"], cand["end"]
            if s < 0 or e > len(body) or s >= e:
                continue
            if not np.any(occupied[s:e]):
                occupied[s:e] = True
                selected.append(cand)

        selected.sort(key=lambda x: x["start"])
        return selected, {k: round(v, 3) for k, v in tactic_scores.items()}

    @classmethod
    def analyze_header_anomalies(cls, sender: str, subject: str) -> List[Dict[str, str]]:
        """
        Analisa anomalias no cabeçalho do e-mail (Remetente e Assunto) para enriquecer o XAI.
        """
        anomalies: List[Dict[str, str]] = []
        sender_clean = (sender or "").strip()
        subject_clean = (subject or "").strip()

        if sender_clean:
            # Extrai endereço de e-mail se estiver no formato "Nome <email@dominio.com>"
            email_match = re.search(r"([a-zA-Z0-9_.+-]+@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+))", sender_clean)
            if email_match:
                full_addr, domain = email_match.group(1).lower(), email_match.group(2).lower()
                display_part = sender_clean[:email_match.start()].lower()

                # Verifica se o nome de exibição cita uma marca conhecida mas o domínio não corresponde
                known_brands = ["paypal", "microsoft", "google", "apple", "amazon", "netflix", "nubank", "itau", "itaú", "bradesco", "santander", "caixa", "correios", "gov.br", "bank", "banco"]
                for brand in known_brands:
                    clean_brand = brand.replace("ú", "u")
                    if brand in display_part and clean_brand not in domain:
                        anomalies.append({
                            "field": "Remetente (Spoofing)",
                            "severity": "high",
                            "detail": f"O nome de exibição menciona '{brand.upper()}', mas o domínio real de envio é '{domain}' (possível Display Name Spoofing).",
                        })
                        break

                # Domínios gratuitos enviando cobranças ou alertas corporativos
                free_domains = {"gmail.com", "hotmail.com", "outlook.com", "yahoo.com", "bol.com.br", "uol.com.br"}
                if domain in free_domains and any(b in display_part for b in ["suporte", "security", "segurança", "banco", "bank", "admin", "central", "financeiro"]):
                    anomalies.append({
                        "field": "Remetente (Domínio Gratuito)",
                        "severity": "medium",
                        "detail": f"Conta institucional/suporte utilizando provedor de e-mail gratuito ({domain}).",
                    })

                # Domínio com hífens suspeitos ou TLDs de risco
                if re.search(r"-(verify|security|login|update|account|seguranca|atualiza|suporte)", domain) or domain.endswith((".xyz", ".top", ".tk", ".ru", ".info")):
                    anomalies.append({
                        "field": "Domínio do Remetente",
                        "severity": "high",
                        "detail": f"O domínio '{domain}' apresenta padrão típico de domínio recém-registrado para phishing (Typosquatting / Lookalike Domain).",
                    })

        if subject_clean:
            upper_chars = sum(1 for c in subject_clean if c.isupper())
            alpha_chars = sum(1 for c in subject_clean if c.isalpha())
            if alpha_chars > 6 and (upper_chars / alpha_chars) > 0.6:
                anomalies.append({
                    "field": "Assunto (Caixa Alta)",
                    "severity": "medium",
                    "detail": "Uso excessivo de letras MAIÚSCULAS no assunto para forçar atenção imediata.",
                })
            if any(w in subject_clean.lower() for w in ["urgent", "urgente", "suspended", "suspensa", "bloqueada", "bloqueado", "action required", "ação necessária", "último aviso"]):
                anomalies.append({
                    "field": "Assunto (Gatilho de Pressão)",
                    "severity": "high",
                    "detail": "O assunto emprega termos de urgência/coerção para induzir abertura impulsiva.",
                })

        return anomalies

