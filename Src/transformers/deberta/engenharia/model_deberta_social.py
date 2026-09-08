import torch
import torch.nn as nn
from transformers import AutoModel

class DebertaSocialModel(nn.Module):
    def __init__(
        self,
        num_social_features: int,
        model_name: str = "microsoft/deberta-v3-base",
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.deberta = AutoModel.from_pretrained(model_name)
        deberta_hidden_size = self.deberta.config.hidden_size 
        self.social_network = nn.Sequential(
            nn.Linear(num_social_features, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        fused_dim = deberta_hidden_size + 16
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 1)
        )

    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor, 
        social_input: torch.Tensor
    ) -> torch.Tensor:
        
        # Passa o texto pelo DeBERTa
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        social_output = self.social_network(social_input)
        fused = torch.cat((cls_output, social_output), dim=1)
        logits = self.fusion_network(fused)
        
        return logits
