import torch
import torch.nn as nn
from transformers import AutoModel

class BertBaseline(nn.Module):
    """
    Arquitetura BERT Baseline para deteccao de Phishing.
    
    Recebe apenas o texto cru do email tokenizado.
    Utiliza a representacao [CLS] para classificar entre Phishing e Legitimo.
    """
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
    ):
        super().__init__()
        
        # ==========================================
        # PROCESSAMENTO TEXTUAL (NLP via BERT)
        # ==========================================
        self.bert = AutoModel.from_pretrained(model_name)
        
        # O tamanho oculto padrao do BERT-base eh 768
        bert_hidden_size = self.bert.config.hidden_size
        
        # ==========================================
        # CLASSIFICADOR BASELINE
        # ==========================================
        # Camada densa direta a partir do output do BERT (sem Dropout customizado,
        # pois queremos o baseline mais estrito possivel para comparacao)
        self.classifier = nn.Linear(bert_hidden_size, 1)

    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        
        # Passa o texto pelo BERT
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extrai o estado do token [CLS] (primeiro token, indice 0)
        cls_output = bert_outputs.last_hidden_state[:, 0, :]
        
        # Classificacao final
        logits = self.classifier(cls_output)
        
        return logits
