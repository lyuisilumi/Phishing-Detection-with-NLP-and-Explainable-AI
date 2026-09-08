from pathlib import Path
from typing import Any
import argparse
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

# Adiciona o diretorio base ao path
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from model_roberta_mt import RobertaMultiTask

MODEL_NAME = "roberta-base"
MODEL_DIR = BASE_DIR / "Models" / "transformers" / "roberta_multitask"
METRICS_PATH = MODEL_DIR / "metrics.json"
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_features.csv"
RANDOM_STATE = 42

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
IGNORE_COLS = {TEXT_COLUMN, LABEL_COLUMN, "source", "channel"}


class RobertaMTDataset(Dataset):
    """Dataset PyTorch para o RoBERTa Multi-Task Learning."""

    def __init__(self, tokenized_data: dict[str, Any]) -> None:
        self.input_ids = tokenized_data["input_ids"]
        self.attention_mask = tokenized_data["attention_mask"]
        self.labels = tokenized_data["labels"]
        self.social_features = tokenized_data["social_features"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[index], dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.float),
            "social_features": torch.tensor(self.social_features[index], dtype=torch.float),
        }


def load_and_preprocess_mt_data(
    path: str | Path = DATASET_FILE,
    model_name: str = MODEL_NAME,
    max_length: int = 128
) -> dict[str, Any]:
    """Carrega dados, extrai features sociais, aplica MinMaxScaler e tokeniza."""
    df = pd.read_csv(path).dropna(subset=[TEXT_COLUMN, LABEL_COLUMN])
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    
    # Identifica colunas de features sociais
    feature_cols = [col for col in df.columns if col not in IGNORE_COLS]
    
    # Aplica MinMaxScaler nas features sociais para o escopo [0, 1]
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    train_val_df, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df[LABEL_COLUMN])
    train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=RANDOM_STATE, stratify=train_val_df[LABEL_COLUMN])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _prepare_split(split_df: pd.DataFrame) -> dict[str, Any]:
        tokenized = tokenizer(
            split_df[TEXT_COLUMN].tolist(),
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        tokenized["labels"] = split_df[LABEL_COLUMN].tolist()
        tokenized["social_features"] = split_df[feature_cols].values.tolist()
        return tokenized

    return {
        "train": _prepare_split(train_df),
        "validation": _prepare_split(val_df),
        "test": _prepare_split(test_df),
        "num_social_features": len(feature_cols)
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Calcula metricas de classificacao para a tarefa principal de Phishing."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    print("\n--- Resultados da Avaliacao ---")
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
    }


def evaluate_model(
    model: RobertaMultiTask,
    data_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module
) -> dict[str, Any]:
    """Avalia o modelo Multi-Task."""
    model.eval()
    losses = []
    losses_phish = []
    losses_soc = []
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device).unsqueeze(1)
            social_targets = batch["social_features"].to(device)

            phishing_logits, social_logits = model(input_ids, attention_mask)
            
            loss_phish = criterion(phishing_logits, labels)
            loss_soc = criterion(social_logits, social_targets)
            loss = loss_phish + loss_soc

            losses.append(loss.item())
            losses_phish.append(loss_phish.item())
            losses_soc.append(loss_soc.item())
            
            probs = torch.sigmoid(phishing_logits)
            batch_preds = (probs >= 0.5).long()

            predictions.extend(batch_preds.cpu().numpy())
            true_labels.extend(batch["labels"].cpu().numpy())

    metrics = compute_metrics(np.array(true_labels), np.array(predictions))
    metrics["loss_total"] = float(np.mean(losses)) if losses else 0.0
    metrics["loss_phish"] = float(np.mean(losses_phish)) if losses_phish else 0.0
    metrics["loss_soc"] = float(np.mean(losses_soc)) if losses_soc else 0.0
    return metrics


def save_results(
    model: RobertaMultiTask,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    model_name: str = MODEL_NAME,
    output_dir: str | Path = MODEL_DIR,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path / "pytorch_model_mt.bin")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(output_path)

    results = {
        "model_name": model_name,
        "task": "binary_phishing_and_social_multitask_roberta",
        "labels": {"0": "legitimo", "1": "phishing"},
        "validation": validation_metrics,
        "test": test_metrics,
    }

    metrics_path = output_path / "metrics_mt.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def train_model(
    dataset_path: str | Path = DATASET_FILE,
    model_name: str = MODEL_NAME,
    max_length: int = 128,
    epochs: int = 1, # 1 epoca conforme mencao do baseline, mantemos igual para MT
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> dict[str, Any]:
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[INFO] Preparando dataset Multi-Task...")
    data_split = load_and_preprocess_mt_data(
        path=dataset_path,
        model_name=model_name,
        max_length=max_length,
    )

    train_dataset = RobertaMTDataset(data_split["train"])
    validation_dataset = RobertaMTDataset(data_split["validation"])
    test_dataset = RobertaMTDataset(data_split["test"])
    
    num_social_features = data_split["num_social_features"]
    print(f"[INFO] Features Sociais identificadas: {num_social_features}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = RobertaMultiTask(model_name=model_name, num_social_features=num_social_features)
    model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps,
    )

    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device).unsqueeze(1)
            social_targets = batch["social_features"].to(device)

            optimizer.zero_grad()
            phishing_logits, social_logits = model(input_ids, attention_mask)
            
            loss_phish = criterion(phishing_logits, labels)
            loss_soc = criterion(social_logits, social_targets)
            
            loss = loss_phish + loss_soc
            loss.backward()

            optimizer.step()
            scheduler.step()

            epoch_losses.append(loss.item())
            progress_bar.set_postfix(loss=f"{np.mean(epoch_losses):.4f}")

        validation_metrics = evaluate_model(model, validation_loader, device, criterion)
        print(
            f"[Validacao] epoch={epoch + 1} "
            f"loss={validation_metrics['loss_total']:.4f} (phish={validation_metrics['loss_phish']:.4f}) "
            f"accuracy={validation_metrics['accuracy']:.4f} "
            f"f1={validation_metrics['f1_score']:.4f}"
            f"\n{classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0)}"
        )

    print("Calculando metricas no conjunto de teste...")
    test_metrics = evaluate_model(model, test_loader, device, criterion)

    save_results(model, validation_metrics, test_metrics, model_name=model_name)

    return {
        "validation": validation_metrics,
        "test": test_metrics,
        "model_dir": str(MODEL_DIR),
        "metrics_path": str(METRICS_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina RoBERTa Multi-Task Learning.")
    parser.add_argument("--path", type=Path, default=DATASET_FILE)
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()

    results = train_model(
        dataset_path=args.path,
        model_name=args.model_name,
        max_length=args.max_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    print("\n[OK] Treinamento RoBERTa Multi-Task concluido.")
    print(f"Modelo salvo em: {results['model_dir']}")
    print(f"Metricas salvas em: {results['metrics_path']}")
    print(f"Teste accuracy: {results['test']['accuracy']:.4f}")
    print(f"Teste f1-score: {results['test']['f1_score']:.4f}")


if __name__ == "__main__":
    main()
