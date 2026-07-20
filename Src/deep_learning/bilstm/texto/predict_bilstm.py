from pathlib import Path
import argparse

import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parents[4]
MODEL_PATH = BASE_DIR / "Models" / "deep_learning" / "bilstm_model.keras"


def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Modelo BiLSTM nao encontrado. Execute train_bilstm.py primeiro.")
    return tf.keras.models.load_model(MODEL_PATH)


def predict_text(text: str) -> dict:
    model = load_model()
    probability = float(model.predict(tf.constant([text], dtype=tf.string), verbose=0).ravel()[0])
    label = int(probability >= 0.5)
    return {"label": label, "probability": probability}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicao com BiLSTM textual puro.")
    parser.add_argument("text", help="Texto do email para classificar.")
    args = parser.parse_args()
    print(predict_text(args.text))


if __name__ == "__main__":
    main()
