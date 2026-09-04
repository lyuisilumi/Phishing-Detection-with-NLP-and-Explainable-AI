from pathlib import Path
from typing import Any
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, classification_report
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

# Adiciona o diretorio base ao path para importar o tokenizer e o modelo
CURRENT_DIR = Path(__file__).resolve().parent
BASE_DIR = CURRENT_DIR.parents[3]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

# Importa o tokenizer generico que criamos no distilbert
from Src.transformers.distilbert.texto.tokenizer_hf import DEFAULT_DATASET_FILE, load_tokenizer, prepare_transformer_data
from model_roberta import RobertaBaseline

MODEL_NAME = "roberta-base"
MODEL_DIR = BASE_DIR / "Models" / "transformers" / "roberta_baseline"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42


class RobertaDataset(Dataset):
    """Dataset PyTorch para o RoBERTa Baseline."""

    def __init__(self, tokenized_data: dict[str, Any]) -> None:
        self.input_ids = tokenized_data["input_ids"]
        self.attention_mask = tokenized_data["attention_mask"]
        self.labels = tokenized_data["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.input_ids[index], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[index], dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.float), # BCEWithLogitsLoss exige float
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Calcula metricas principais para classificacao binaria."""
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
    model: RobertaBaseline,
    data_loader: DataLoader,
    device: torch.device,
    criterion: nn.Module
) -> dict[str, Any]:
    """Avalia o modelo e retorna loss media e metricas."""
    model.eval()
    losses = []
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device).unsqueeze(1)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            losses.append(loss.item())
            
            # Sigmoide e threshold de 0.5 para predicao binaria
            probs = torch.sigmoid(logits)
            batch_preds = (probs >= 0.5).long()

            predictions.extend(batch_preds.cpu().numpy())
            true_labels.extend(batch["labels"].cpu().numpy())

    metrics = compute_metrics(np.array(true_labels), np.array(predictions))
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def save_results(
    model: RobertaBaseline,
    tokenizer: Any,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    model_name: str = MODEL_NAME,
    output_dir: str | Path = MODEL_DIR,
) -> None:
    """Salva os pesos do modelo (state_dict), tokenizer e relatorio de metricas."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path / "pytorch_model.bin")
    tokenizer.save_pretrained(output_path)

    results = {
        "model_name": model_name,
        "task": "binary_email_phishing_classification_roberta",
        "labels": {"0": "legitimo", "1": "phishing"},
        "validation": validation_metrics,
        "test": test_metrics,
    }

    metrics_path = output_path / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)


def train_model(
    dataset_path: str | Path = DEFAULT_DATASET_FILE,
    model_name: str = MODEL_NAME,
    max_length: int = 128,
    epochs: int = 1, # Ajustado para 1 epoca conforme o walkthrough
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> dict[str, Any]:
    """Treina RoBERTa Baseline usando BCEWithLogitsLoss."""
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenized_data = prepare_transformer_data(
        path=dataset_path,
        model_name=model_name,
        max_length=max_length,
    )

    train_dataset = RobertaDataset(tokenized_data["train"])
    validation_dataset = RobertaDataset(tokenized_data["validation"])
    test_dataset = RobertaDataset(tokenized_data["test"])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = RobertaBaseline(model_name=model_name)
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

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()

            optimizer.step()
            scheduler.step()

            epoch_losses.append(loss.item())
            progress_bar.set_postfix(loss=f"{np.mean(epoch_losses):.4f}")

        validation_metrics = evaluate_model(model, validation_loader, device, criterion)
        print(
            f"[Validacao] epoch={epoch + 1} "
            f"loss={validation_metrics['loss']:.4f} "
            f"accuracy={validation_metrics['accuracy']:.4f} "
            f"f1={validation_metrics['f1_score']:.4f}"
        )

    print("Calculando metricas no conjunto de teste...")
    test_metrics = evaluate_model(model, test_loader, device, criterion)

    tokenizer = load_tokenizer(model_name)
    save_results(model, tokenizer, validation_metrics, test_metrics, model_name=model_name)

    return {
        "validation": validation_metrics,
        "test": test_metrics,
        "model_dir": str(MODEL_DIR),
        "metrics_path": str(METRICS_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina RoBERTa Baseline para detectar emails phishing.")
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_FILE)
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

    print("\n[OK] Treinamento RoBERTa Baseline concluido.")
    print(f"Modelo salvo em: {results['model_dir']}")
    print(f"Metricas salvas em: {results['metrics_path']}")
    print(f"Teste accuracy: {results['test']['accuracy']:.4f}")
    print(f"Teste f1-score: {results['test']['f1_score']:.4f}")


if __name__ == "__main__":
    main()
