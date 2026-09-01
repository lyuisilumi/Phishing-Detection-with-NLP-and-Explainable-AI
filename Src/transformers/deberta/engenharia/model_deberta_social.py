import torch
import torch.nn as nn
from transformers import AutoModel

class DebertaSocialModel(nn.Module):
    """
    Arquitetura Multi-Input (Late Fusion) usando DeBERTa para deteccao de Phishing.
    
    Entradas:
    1. input_ids, attention_mask: Texto tokenizado para o DeBERTa
    2. social_input: Vetor de features de engenharia social extraidas.
    """
    def __init__(
        self,
        num_social_features: int,
        model_name: str = "microsoft/deberta-v3-base",
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        
        # ==========================================
        # ENTRADA 1: PROCESSAMENTO TEXTUAL (NLP via DeBERTa)
        # ==========================================
        self.deberta = AutoModel.from_pretrained(model_name)
        deberta_hidden_size = self.deberta.config.hidden_size # 768
        
        # ==========================================
        # ENTRADA 2: PROCESSAMENTO DE ENGENHARIA SOCIAL
        # ==========================================
        self.social_network = nn.Sequential(
            nn.Linear(num_social_features, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        
        # ==========================================
        # FUSAO MULTI-INPUT
        # ==========================================
        # Concatena a saida [CLS] do DeBERTa com a saida da rede social
        fused_dim = deberta_hidden_size + 16
        
        self.fusion_network = nn.Sequential(
            nn.Linear(fused_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            # Saída final de dimensão 1, SEM sigmoid (Logits brutos para BCEWithLogitsLoss)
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
        
        # Extrai o estado do token [CLS] (primeiro token, indice 0)
        # O DeBERTa nao retorna pooler_output por padrao, entao usamos a last_hidden_state
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Processa as features sociais
        social_output = self.social_network(social_input)
        
        # Fusao (concatenacao no eixo 1)
        fused = torch.cat((cls_output, social_output), dim=1)
        
        # Classificacao final
        logits = self.fusion_network(fused)
        
        return logits
