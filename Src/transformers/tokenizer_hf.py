from pathlib import Path
from typing import Any
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_unificado.csv"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
RANDOM_STATE = 42


def load_dataset(path: str | Path = DEFAULT_DATASET_FILE) -> pd.DataFrame:
    """Carrega o CSV processado contendo apenas texto do email e label."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset nao encontrado em: {dataset_path}")

    df = pd.read_csv(dataset_path)
    required_columns = {TEXT_COLUMN, LABEL_COLUMN}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Colunas obrigatorias ausentes no CSV: {sorted(missing_columns)}")

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna().copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    validation_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Separa o dataset em treino, validacao e teste mantendo a proporcao das classes."""
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=df[LABEL_COLUMN],
    )

    train_df, validation_df = train_test_split(
        train_val_df,
        test_size=validation_size,
        random_state=RANDOM_STATE,
        stratify=train_val_df[LABEL_COLUMN],
    )

    return train_df, validation_df, test_df


def load_tokenizer(model_name: str = "distilbert-base-uncased") -> AutoTokenizer:
    """Carrega o tokenizador Hugging Face associado ao modelo escolhido."""
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_texts(
    tokenizer: AutoTokenizer,
    texts: list[str],
    max_length: int = 128,
) -> dict[str, list[list[int]]]:
    """Transforma textos em input_ids e attention_mask para modelos Transformer."""
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
    )


def _prepare_split(
    tokenizer: AutoTokenizer,
    df: pd.DataFrame,
    max_length: int,
) -> dict[str, Any]:
    tokenized_data = tokenize_texts(
        tokenizer=tokenizer,
        texts=df[TEXT_COLUMN].tolist(),
        max_length=max_length,
    )
    tokenized_data["labels"] = df[LABEL_COLUMN].tolist()
    return tokenized_data


def prepare_transformer_data(
    path: str | Path = DEFAULT_DATASET_FILE,
    model_name: str = "distilbert-base-uncased",
    max_length: int = 128,
) -> dict[str, dict[str, Any]]:
    """Carrega, divide e tokeniza o dataset para treinamento futuro com DistilBERT."""
    df = load_dataset(path)
    train_df, validation_df, test_df = split_dataset(df)
    tokenizer = load_tokenizer(model_name)

    return {
        "train": _prepare_split(tokenizer, train_df, max_length),
        "validation": _prepare_split(tokenizer, validation_df, max_length),
        "test": _prepare_split(tokenizer, test_df, max_length),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara dados tokenizados para Transformers.")
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_FILE)
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    data = prepare_transformer_data(
        path=args.path,
        model_name=args.model_name,
        max_length=args.max_length,
    )
    print("[OK] Base tokenizada para Transformers.")
    print(f"Treino    : {len(data['train']['labels'])} exemplos")
    print(f"Validacao : {len(data['validation']['labels'])} exemplos")
    print(f"Teste     : {len(data['test']['labels'])} exemplos")


if __name__ == "__main__":
    main()
