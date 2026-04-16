import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from scipy.sparse import hstack
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data" / "processed" / "emails_unificados.csv"
MODELS_DIR = BASE_DIR / "models"

# Táticas extraídas previamente pelo features.py
TACTIC_COLUMNS = ["urgency", "authority", "fear", "reward", "trust"]


def get_dataset() -> pd.DataFrame:
    """Carrega e garante que o dataset está pronto para o modelo."""
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em: {DATASET_FILE}\n"
            f"Execute primeiro: python Src/preprocessing.py"
        )
    return pd.read_csv(DATASET_FILE)


def evaluate_model(y_true, y_pred, y_probs, model_name: str):
    """Encapsula a lógica de avaliação mantendo o código DRY."""
    print(f"\n[{model_name.upper()}] - Avaliação")
    print("-" * 50)
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"]))
    
    auc = roc_auc_score(y_true, y_probs)
    print(f"ROC AUC Score: {auc:.4f}")
    print("-" * 50)


def train_baseline_models(df: pd.DataFrame):
    """
    Treina modelos clássicos usando TF-IDF + Features de Engenharia Social (Fase 2 do Ante-Projeto).
    """
    # Early Return em caso de dataset minúsculo
    if len(df) < 50:
        print("[ERRO] Dataset insuficiente para treinamento.")
        return

    print("\n[INFO] Separando features textuais e de engenharia social...")
    X_text = df["text"].astype(str).tolist()
    
    # Tratamento de erro caso alguma feature tática não tenha sido gerada
    missing_cols = [col for col in TACTIC_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"As colunas {missing_cols} não existem no dataset. Rode o preprocessing.py")
        
    X_tactics = df[TACTIC_COLUMNS].values
    y = df["label"].values

    print("[INFO] Criando TF-IDF Vectorizer (max_features=5000)...")
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X_text_tfidf = tfidf.fit_transform(X_text)

    # Combinando TF-IDF Textual (NLP Clássico) + Táticas de Manipulação (Engenharia Social)
    print("[INFO] Combinando Matriz Textual com Features Táticas...")
    X_combined = hstack([X_text_tfidf, X_tactics])

    print("[INFO] Dividindo base de Treino e Teste (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.20, random_state=42, stratify=y
    )

    # ==========================================
    # MODELO 1: Regressão Logística
    # ==========================================
    lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    print("\n[INFO] Treinando Regressão Logística...")
    lr_model.fit(X_train, y_train)
    
    y_pred_lr = lr_model.predict(X_test)
    y_probs_lr = lr_model.predict_proba(X_test)[:, 1]
    evaluate_model(y_test, y_pred_lr, y_probs_lr, "Logistic Regression")

    # ==========================================
    # MODELO 2: Random Forest
    # ==========================================
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")
    print("\n[INFO] Treinando Random Forest...")
    rf_model.fit(X_train, y_train)
    
    y_pred_rf = rf_model.predict(X_test)
    y_probs_rf = rf_model.predict_proba(X_test)[:, 1]
    evaluate_model(y_test, y_pred_rf, y_probs_rf, "Random Forest")

    # Salvar modelos na pasta models
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_model, MODELS_DIR / "baseline_lr.pkl")
    joblib.dump(rf_model, MODELS_DIR / "baseline_rf.pkl")
    joblib.dump(tfidf, MODELS_DIR / "tfidf_vectorizer.pkl")
    print(f"\n[SUCESSO] Modelos salvos no diretório: {MODELS_DIR}")


def main():
    try:
        df = get_dataset()
        print(f"[OK] Dataset carregado com sucesso. {len(df)} linhas.")
        train_baseline_models(df)
    except Exception as e:
        print(f"\n[ERRO CRÍTICO] Falha na execução da Fase 2: {e}")


if __name__ == "__main__":
    main()