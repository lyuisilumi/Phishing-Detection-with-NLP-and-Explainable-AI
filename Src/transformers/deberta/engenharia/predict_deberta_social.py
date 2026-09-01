from pathlib import Path
import argparse
import sys
import numpy as np
import torch
from transformers import AutoTokenizer

# Configurar path para importar o extrator de features do Eixo 2
SRC_DIR = Path(__file__).resolve().parents[3]
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from features import FeatureExtractor

# Configurar path para importar o modelo DeBERTa
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from model_deberta_social import DebertaSocialModel

BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_PATH = BASE_DIR / "Models" / "transformers" / "deberta_social_model.pt"

def load_model(num_social_features: int, device: torch.device) -> DebertaSocialModel:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo Hibrido DeBERTa nao encontrado. Execute train_deberta_social.py primeiro.")
    
    model = DebertaSocialModel(num_social_features=num_social_features, model_name="microsoft/deberta-v3-base")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_text_and_features(text: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Extrair as variaveis de engenharia social do texto cru em tempo real
    extracted_features = FeatureExtractor._extract_features_row(text)
    
    # Garantir vetor ordenado de acordo com a lista final de features no treino
    metadata_cols = ["text", "label", "source", "channel"]
    feature_keys = [k for k in extracted_features.keys() if k not in metadata_cols]
    
    # Vetor de entrada de features de engenharia social
    social_vector = np.array([[extracted_features[k] for k in feature_keys]], dtype=np.float32)
    social_tensor = torch.tensor(social_vector).to(device)
    
    # 2. Inicializar Tokenizer e Modelo
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=False)
    model = load_model(num_social_features=len(feature_keys), device=device)
    
    # Tokenizacao do texto
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=250,
        return_tensors="pt"
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    
    # 3. Executar predição multi-input
    with torch.no_grad():
        logits = model(input_ids, attention_mask, social_tensor)
        probability = torch.sigmoid(logits).item()
        
    label = int(probability >= 0.5)
    
    return {
        "label": label, 
        "probability": probability,
        "extracted_social_features_count": len(feature_keys)
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Predicao com Modelo Hibrido DeBERTa (Multi-Input).")
    parser.add_argument("text", help="Texto do email para classificar.")
    args = parser.parse_args()
    
    result = predict_text_and_features(args.text)
    print("\n================ PREDIÇÃO HÍBRIDA (DeBERTa + SOCIAL) ================")
    print(f"[*] Classificação: {'Phishing' if result['label'] == 1 else 'Legítimo'}")
    print(f"[*] Probabilidade de Phishing: {result['probability'] * 100:.2f}%")
    print(f"[*] Features de Engenharia Social processadas: {result['extracted_social_features_count']}")
    print("=====================================================================")


if __name__ == "__main__":
    main()
