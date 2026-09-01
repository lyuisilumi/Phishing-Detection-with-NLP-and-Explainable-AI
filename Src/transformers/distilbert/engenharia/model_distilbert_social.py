import torch
import torch.nn as nn
from transformers import DistilBertModel

class DistilBertSocial(nn.Module):
    """
    Modelo DistilBERT com Fusão Tardia (Late Fusion) para detecção de phishing.
    Concatena a representação do token [CLS] (768 dimensões) do texto com
    as features de engenharia social extraídas.
    """
    def __init__(self, model_name: str = "distilbert-base-uncased", num_social_features: int = 33):
        super().__init__()
        # Carrega o encoder base do DistilBERT
        self.distilbert = DistilBertModel.from_pretrained(model_name)
        
        # O tamanho oculto padrao do DistilBERT eh 768
        hidden_size = self.distilbert.config.hidden_size
        combined_features_dim = hidden_size + num_social_features
        
        # Classificador final binario
        self.classifier = nn.Linear(combined_features_dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, social_features: torch.Tensor) -> torch.Tensor:
        # Extrai features do texto
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # O DistilBERT nao possui 'pooler_output' como o RoBERTa/BERT.
        # Por padrao, pegamos o vetor correspondente ao primeiro token [CLS] (indice 0)
        cls_representation = outputs.last_hidden_state[:, 0, :]
        
        # Concatena a representacao do texto com as features numericas (Fusao)
        combined_features = torch.cat((cls_representation, social_features), dim=1)
        
        # Logit final para predicao
        logits = self.classifier(combined_features)
        
        return logits
