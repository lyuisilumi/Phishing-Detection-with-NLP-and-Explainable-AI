from pathlib import Path
import argparse

import joblib


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "Models" / "classical_ml"
DEFAULT_MODEL = "logistic_regression.pkl"


def load_artifacts(model_name: str = DEFAULT_MODEL):
    vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"
    model_path = MODELS_DIR / model_name

    if not vectorizer_path.exists() or not model_path.exists():
        raise FileNotFoundError("Artefatos classicos nao encontrados. Execute train_classical.py primeiro.")

    return joblib.load(vectorizer_path), joblib.load(model_path)


def predict_text(text: str, model_name: str = DEFAULT_MODEL) -> dict:
    vectorizer, model = load_artifacts(model_name)
    X = vectorizer.transform([text])
    probability = float(model.predict_proba(X)[0][1])
    label = int(probability >= 0.5)
    return {"label": label, "probability": probability}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicao classica com TF-IDF textual puro.")
    parser.add_argument("text", help="Texto do email para classificar.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Arquivo do modelo em Models/classical_ml.")
    args = parser.parse_args()

    result = predict_text(args.text, args.model)
    print(result)


if __name__ == "__main__":
    main()
