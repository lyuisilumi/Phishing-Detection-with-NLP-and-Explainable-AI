from pathlib import Path
import argparse
import sys
import numpy as np
import tensorflow as tf

# Configurar path para importar o extrator de features do Eixo 2
SRC_DIR = Path(__file__).resolve().parents[3]
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from features import FeatureExtractor

BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_PATH = BASE_DIR / "Models" / "deep_learning" / "bilstm_social_model.keras"


def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo Hibrido BiLSTM nao encontrado. Execute train_bilstm_social.py primeiro.")
    return tf.keras.models.load_model(MODEL_PATH)


def predict_text_and_features(text: str) -> dict:
    model = load_model()
    
    # 1. Extrair as variaveis de engenharia social do texto cru em tempo real
    extracted_features = FeatureExtractor._extract_features_row(text)
    
    # Garantir vetor ordenado de acordo com a lista final de features no treino
    # (Todas as chaves do extrator exceto metadados)
    metadata_cols = ["text", "label", "source", "channel"]
    feature_keys = [k for k in extracted_features.keys() if k not in metadata_cols]
    
    # Vetor de entrada de features de engenharia social
    social_vector = np.array([[extracted_features[k] for k in feature_keys]], dtype=np.float32)
    
    # 2. Executar predição multi-input
    prediction_inputs = {
        "text_input": tf.constant([text], dtype=tf.string),
        "social_input": tf.constant(social_vector, dtype=tf.float32)
    }
    
    probability = float(model.predict(prediction_inputs, verbose=0).ravel()[0])
    label = int(probability >= 0.5)
    return {
        "label": label, 
        "probability": probability,
        "extracted_social_features_count": len(feature_keys)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicao com Modelo Hibrido BiLSTM (Multi-Input).")
    parser.add_argument("text", help="Texto do email para classificar.")
    args = parser.parse_args()
    
    result = predict_text_and_features(args.text)
    print("\n================ PREDIÇÃO HÍBRIDA (BiLSTM + SOCIAL) ================")
    print(f"[*] Classificação: {'Phishing' if result['label'] == 1 else 'Legítimo'}")
    print(f"[*] Probabilidade de Phishing: {result['probability'] * 100:.2f}%")
    print(f"[*] Features de Engenharia Social processadas: {result['extracted_social_features_count']}")
    print("====================================================================")


if __name__ == "__main__":
    main()
