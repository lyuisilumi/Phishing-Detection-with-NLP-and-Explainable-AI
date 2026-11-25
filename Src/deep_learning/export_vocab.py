from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from keras.layers.preprocessing.text_vectorization import DEFAULT_STRIP_REGEX
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_unificado.csv"
VOCAB_OUTPUT = BASE_DIR / "Models" / "deep_learning" / "text_vectorizer_vocab.json"


def export_vocabulary(
    max_tokens: int = 20000,
    sequence_length: int = 250,
) -> Path:
    """
    Reproduz o split estratificado exato do treinamento (train_bilstm.py / train_lstm.py),
    adapta o TextVectorization no conjunto de treino e exporta o vocabulário para JSON.
    """
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset não encontrado em: {DATASET_FILE}")

    df = pd.read_csv(DATASET_FILE, usecols=["text", "label"])
    df = df.dropna(subset=["text", "label"]).copy()
    texts = df["text"].astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.int32)

    X_train_full, _, y_train_full, _ = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    X_train, _, _, _ = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=42,
        stratify=y_train_full,
    )

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize="lower_and_strip_punctuation",
    )
    vectorizer.adapt(X_train)
    vocab = vectorizer.get_vocabulary()

    payload = {
        "max_tokens": max_tokens,
        "sequence_length": sequence_length,
        "strip_regex": DEFAULT_STRIP_REGEX,
        "vocabulary": vocab,
    }
    VOCAB_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_OUTPUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Vocabulário ({len(vocab)} tokens) exportado para: {VOCAB_OUTPUT}")
    return VOCAB_OUTPUT


if __name__ == "__main__":
    export_vocabulary()
