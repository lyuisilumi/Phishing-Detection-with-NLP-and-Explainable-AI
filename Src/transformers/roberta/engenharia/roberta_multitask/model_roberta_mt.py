import torch
import torch.nn as nn
from transformers import RobertaModel

class RobertaMultiTask(nn.Module):
    """
    Modelo RoBERTa Multi-Task Learning.
    Possui duas cabeças independentes:
    1. Classificador de Phishing (Binario)
    2. Classificador Auxiliar Multi-Label (Engenharia Social)
    """
    def __init__(self, model_name: str = "roberta-base", num_social_features: int = 10):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        
        # Cabeca 1: Classificacao Principal (Phishing - 1 logit para BCEWithLogitsLoss)
        self.phishing_classifier = nn.Linear(self.roberta.config.hidden_size, 1)
        
        # Cabeca 2: Classificacao Auxiliar (Engenharia Social)
        self.social_classifier = nn.Linear(self.roberta.config.hidden_size, num_social_features)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        pooler_output = outputs.pooler_output
        
        phishing_logits = self.phishing_classifier(pooler_output)
        social_logits = self.social_classifier(pooler_output)
        
        return phishing_logits, social_logits
