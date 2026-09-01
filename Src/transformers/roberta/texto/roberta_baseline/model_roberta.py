import torch
import torch.nn as nn
from transformers import RobertaModel

class RobertaBaseline(nn.Module):
    """
    Modelo RoBERTa Baseline para deteccao de phishing.
    Utiliza o pooler_output do transformer para classificar o texto.
    """
    def __init__(self, model_name: str = "roberta-base", num_classes: int = 1):
        super().__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.roberta.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # O pooler_output eh a representacao do token [CLS] pos-processada
        pooler_output = outputs.pooler_output
        logits = self.classifier(pooler_output)
        return logits
