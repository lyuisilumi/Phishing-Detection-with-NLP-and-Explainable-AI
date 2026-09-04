import torch
import torch.nn as nn
from transformers import AutoModel

class DebertaBaseline(nn.Module):
    """
    Arquitetura DeBERTa Baseline para deteccao de Phishing.
    
    Recebe apenas o texto cru do email tokenizado.
    Utiliza a representacao [CLS] para classificar entre Phishing e Legitimo.
    """
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
    ):
        super().__init__()
        
        # ==========================================
        # PROCESSAMENTO TEXTUAL (NLP via DeBERTa)
        # ==========================================
        self.deberta = AutoModel.from_pretrained(model_name)
        
        # O tamanho oculto padrao do DeBERTa v3 base eh 768
        deberta_hidden_size = self.deberta.config.hidden_size
        
        # ==========================================
        # CLASSIFICADOR BASELINE
        # ==========================================
        self.classifier = nn.Linear(deberta_hidden_size, 1)

    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        
        # Passa o texto pelo DeBERTa
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extrai o estado do token [CLS] (primeiro token, indice 0)
        # O DeBERTa nao retorna pooler_output por padrao, entao usamos a last_hidden_state
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Classificacao final
        logits = self.classifier(cls_output)
        
        return logits
