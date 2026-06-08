from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from models_classical import build_logistic_regression, build_random_forest


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_unificado.csv"
MODELS_DIR = BASE_DIR / "Models" / "classical_ml"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"


def load_dataset() -> pd.DataFrame:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset nao encontrado em: {DATASET_FILE}")

    df = pd.read_csv(DATASET_FILE, usecols=[TEXT_COLUMN, LABEL_COLUMN])
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return df


def evaluate_model(y_true, y_pred, y_prob, model_name: str) -> None:
    print(f"\n[{model_name}]")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0))


def train_classical_models() -> None:
    df = load_dataset()
    if len(df) < 50:
        raise ValueError("Dataset insuficiente para treinamento.")

    X_train, X_test, y_train, y_test = train_test_split(
        df[TEXT_COLUMN],
        df[LABEL_COLUMN],
        test_size=0.2,
        random_state=42,
        stratify=df[LABEL_COLUMN],
    )

    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "logistic_regression": build_logistic_regression(),
        "random_forest": build_random_forest(),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.pkl")

    for name, model in models.items():
        print(f"\n[INFO] Treinando {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        y_prob = model.predict_proba(X_test_tfidf)[:, 1]
        evaluate_model(y_test, y_pred, y_prob, name)
        joblib.dump(model, MODELS_DIR / f"{name}.pkl")

    print(f"\n[OK] Modelos classicos salvos em: {MODELS_DIR}")


def main() -> None:
    train_classical_models()


if __name__ == "__main__":
    main()
