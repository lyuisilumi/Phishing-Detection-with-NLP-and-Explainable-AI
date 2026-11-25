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

from model_bilstm import build_bilstm_model, create_text_vectorizer


BASE_DIR = Path(__file__).resolve().parents[4]
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_unificado.csv"
MODELS_DIR = BASE_DIR / "Models" / "deep_learning"
MODEL_PATH = MODELS_DIR / "bilstm_model.keras"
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


def evaluate_model(y_true: np.ndarray, y_prob: np.ndarray) -> None:
    y_pred = (y_prob >= 0.5).astype(int)
    print("\n[BiLSTM] Avaliacao")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0))


def train_bilstm(
    epochs: int = 10,
    batch_size: int = 32,
    max_tokens: int = 20000,
    sequence_length: int = 250,
) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(42)

    # Mostrar dispositivos de hardware (CPU/GPU) disponíveis no TensorFlow para fins didáticos
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"[GPU INFO] GPUs disponiveis encontradas: {gpus}. Executando treinamento com GPU.")
    else:
        print("[GPU INFO] Nenhuma GPU detectada. Executando treinamento com CPU.")

    df = load_dataset()
    if len(df) < 50:
        raise ValueError("Dataset insuficiente para treinamento.")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        df[TEXT_COLUMN].astype(str).tolist(),
        df[LABEL_COLUMN].to_numpy(dtype=np.int32),
        test_size=0.2,
        random_state=42,
        stratify=df[LABEL_COLUMN],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=42,
        stratify=y_train_full,
    )

    vectorizer = create_text_vectorizer(max_tokens=max_tokens, sequence_length=sequence_length)
    vectorizer.adapt(X_train)

    model = build_bilstm_model(vectorizer)
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
    )
    train_ds = tf.data.Dataset.from_tensor_slices((tf.constant(X_train, dtype=tf.string), y_train))
    train_ds = train_ds.shuffle(buffer_size=len(X_train), seed=42).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((tf.constant(X_val, dtype=tf.string), y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[early_stopping],
        verbose=1,
    )

    test_ds = tf.data.Dataset.from_tensor_slices(tf.constant(X_test, dtype=tf.string)).batch(batch_size)
    y_prob = model.predict(test_ds).ravel()
    evaluate_model(y_test, y_prob)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH, save_format="tf")
    print(f"\n[OK] Modelo BiLSTM salvo em: {MODEL_PATH}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina BiLSTM com NLP textual puro.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--sequence-length", type=int, default=250)
    args = parser.parse_args()

    train_bilstm(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
    )


if __name__ == "__main__":
    main()
