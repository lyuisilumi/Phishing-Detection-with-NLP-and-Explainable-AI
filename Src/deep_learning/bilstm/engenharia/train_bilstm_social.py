from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from model_bilstm_social import build_bilstm_model, create_text_vectorizer


BASE_DIR = Path(__file__).resolve().parents[4]
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_features.csv"
MODELS_DIR = BASE_DIR / "Models" / "deep_learning"
MODEL_PATH = MODELS_DIR / "bilstm_social_model.keras"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
METADATA_COLUMNS = ["text", "label", "source", "channel"]


def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset de features nao encontrado em: {DATASET_FILE}")

    # Ler o dataset completo gerado no Eixo 2
    df = pd.read_csv(DATASET_FILE)
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN]).copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)

    # Identificar dinamicamente as colunas de Engenharia Social
    feature_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    
    # Conversao estrita para float32 para evitar conflito de tipos no TensorFlow
    df[feature_cols] = df[feature_cols].astype(np.float32)
    return df, feature_cols


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    y_pred = (y_prob >= 0.5).astype(int)
    print("\n[BiLSTM + Social Engineering] Avaliacao")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0))


def train_bilstm_social(
    epochs: int = 10,
    batch_size: int = 32,
    max_tokens: int = 20000,
    sequence_length: int = 250,
) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(42)

    # ==========================================
    # VERIFICAÇÃO DE GPU (REQUISITO CRÍTICO)
    # ==========================================
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n[GPU INFO] GPUs detectadas: {gpus}. Executando treinamento via hardware de aceleração (GPU).")
        # Opcional: configurar crescimento de memória para evitar sobrealocação
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                print(f"[GPU INFO] Configuração de crescimento de memória: {e}")
    else:
        print("\n[GPU INFO] Nenhuma GPU detectada. Executando em modo CPU.")

    df, feature_cols = load_dataset()
    if len(df) < 50:
        raise ValueError("Dataset insuficiente para treinamento.")

    print(f"\n[*] Total de colunas de Engenharia Social identificadas: {len(feature_cols)}")
    num_social_features = len(feature_cols)

    # Divisão estratificada usando índices do DataFrame
    indices = np.arange(len(df))
    train_idx_full, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=df[LABEL_COLUMN].to_numpy()
    )
    train_idx, val_idx = train_test_split(
        train_idx_full,
        test_size=0.2,
        random_state=42,
        stratify=df.iloc[train_idx_full][LABEL_COLUMN].to_numpy()
    )

    # Preparar Dados textuais (Entrada 1)
    X_text_train = df.iloc[train_idx][TEXT_COLUMN].tolist()
    X_text_val = df.iloc[val_idx][TEXT_COLUMN].tolist()
    X_text_test = df.iloc[test_idx][TEXT_COLUMN].tolist()

    # Preparar Dados numéricos (Entrada 2)
    X_social_train = df.iloc[train_idx][feature_cols].to_numpy()
    X_social_val = df.iloc[val_idx][feature_cols].to_numpy()
    X_social_test = df.iloc[test_idx][feature_cols].to_numpy()

    # Labels
    y_train = df.iloc[train_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)
    y_val = df.iloc[val_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)
    y_test = df.iloc[test_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)

    # Adaptar vetorizador de texto (apenas dados de treino para evitar data leakage)
    vectorizer = create_text_vectorizer(max_tokens=max_tokens, sequence_length=sequence_length)
    vectorizer.adapt(X_text_train)

    # Construir modelo Multi-Input
    model = build_bilstm_model(vectorizer, num_social_features=num_social_features)
    
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )

    # Dataset pipelines estruturando dicionários cujas chaves coincidem com as camadas de entrada
    train_ds = tf.data.Dataset.from_tensor_slices(
        (
            {
                "text_input": tf.constant(X_text_train, dtype=tf.string),
                "social_input": tf.constant(X_social_train, dtype=tf.float32),
            },
            y_train
        )
    )
    train_ds = train_ds.shuffle(buffer_size=len(X_text_train), seed=42).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices(
        (
            {
                "text_input": tf.constant(X_text_val, dtype=tf.string),
                "social_input": tf.constant(X_social_val, dtype=tf.float32),
            },
            y_val
        )
    )
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    print("\n[INFO] Iniciando treinamento do modelo Híbrido BiLSTM...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[early_stopping],
        verbose=1,
    )

    # Teste
    test_ds = tf.data.Dataset.from_tensor_slices(
        {
            "text_input": tf.constant(X_text_test, dtype=tf.string),
            "social_input": tf.constant(X_social_test, dtype=tf.float32),
        }
    ).batch(batch_size)
    
    y_prob = model.predict(test_ds).ravel()
    evaluate_model(y_test, y_prob)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH, save_format="tf")
    print(f"\n[OK] Modelo Híbrido BiLSTM (Multi-Input) salvo em: {MODEL_PATH}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina BiLSTM Multi-Input (Texto + Engenharia Social).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--sequence-length", type=int, default=250)
    args = parser.parse_args()

    train_bilstm_social(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
    )


if __name__ == "__main__":
    main()
