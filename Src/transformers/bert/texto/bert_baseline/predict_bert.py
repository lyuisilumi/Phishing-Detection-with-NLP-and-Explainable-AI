from pathlib import Path
import argparse
import sys
import torch
from transformers import AutoTokenizer

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from model_bert import BertBaseline

BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_PATH = BASE_DIR / "Models" / "transformers" / "bert_baseline_model.pt"

def load_model(device: torch.device) -> BertBaseline:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo Baseline BERT nao encontrado. Execute train_bert.py primeiro.")
    
    model = BertBaseline(model_name="bert-base-uncased")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_text(text: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Inicializar Tokenizer e Modelo
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = load_model(device=device)
    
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
    
    # Executar predição Baseline (Apenas Texto)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probability = torch.sigmoid(logits).item()
        
    label = int(probability >= 0.5)
    
    return {
        "label": label, 
        "probability": probability,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Predicao com Modelo Baseline BERT (Texto Puro).")
    parser.add_argument("text", help="Texto do email para classificar.")
    args = parser.parse_args()
    
    result = predict_text(args.text)
    print("\n================ PREDIÇÃO BASELINE (BERT TEXTO) ================")
    print(f"[*] Classificação: {'Phishing' if result['label'] == 1 else 'Legítimo'}")
    print(f"[*] Probabilidade de Phishing: {result['probability'] * 100:.2f}%")
    print("====================================================================")


if __name__ == "__main__":
    main()
