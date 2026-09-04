from pathlib import Path
from typing import Any
import argparse
import json
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, classification_report
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from tokenizer_hf import DEFAULT_DATASET_FILE, load_tokenizer, prepare_transformer_data


BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = BASE_DIR / "Models" / "transformers" / "distilbert"
METRICS_PATH = MODEL_DIR / "metrics.json"
RANDOM_STATE = 42


class EmailTransformerDataset(Dataset):
    """Dataset PyTorch com os campos esperados pelo DistilBERT."""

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
            "labels": torch.tensor(self.labels[index], dtype=torch.long),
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
    model: AutoModelForSequenceClassification,
    data_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Avalia o modelo e retorna loss media, metricas e matriz de confusao."""
    model.eval()
    losses = []
    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)

            losses.append(outputs.loss.item())
            batch_predictions = torch.argmax(outputs.logits, dim=1)

            predictions.extend(batch_predictions.cpu().numpy())
            true_labels.extend(batch["labels"].cpu().numpy())

    metrics = compute_metrics(np.array(true_labels), np.array(predictions))
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def save_results(
    model: AutoModelForSequenceClassification,
    tokenizer: Any,
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    model_name: str = MODEL_NAME,
    output_dir: str | Path = MODEL_DIR,
) -> None:
    """Salva modelo, tokenizer e relatorio de metricas em disco."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    results = {
        "model_name": model_name,
        "task": "binary_email_phishing_classification",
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
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> dict[str, Any]:
    """Treina DistilBERT usando apenas texto do email e label."""
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenized_data = prepare_transformer_data(
        path=dataset_path,
        model_name=model_name,
        max_length=max_length,
    )

    train_dataset = EmailTransformerDataset(tokenized_data["train"])
    validation_dataset = EmailTransformerDataset(tokenized_data["validation"])
    test_dataset = EmailTransformerDataset(tokenized_data["test"])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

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
            batch = {key: value.to(device) for key, value in batch.items()}

            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            scheduler.step()

            epoch_losses.append(loss.item())
            progress_bar.set_postfix(loss=f"{np.mean(epoch_losses):.4f}")

        validation_metrics = evaluate_model(model, validation_loader, device)
        print(
            f"[Validacao] epoch={epoch + 1} "
            f"loss={validation_metrics['loss']:.4f} "
            f"accuracy={validation_metrics['accuracy']:.4f} "
            f"f1={validation_metrics['f1_score']:.4f}"
        )

    validation_metrics = evaluate_model(model, validation_loader, device)
    test_metrics = evaluate_model(model, test_loader, device)

    tokenizer = load_tokenizer(model_name)
    save_results(model, tokenizer, validation_metrics, test_metrics, model_name=model_name)

    return {
        "validation": validation_metrics,
        "test": test_metrics,
        "model_dir": str(MODEL_DIR),
        "metrics_path": str(METRICS_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina DistilBERT para detectar emails phishing.")
    parser.add_argument("--path", type=Path, default=DEFAULT_DATASET_FILE)
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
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

    print("\n[OK] Treinamento DistilBERT concluido.")
    print(f"Modelo salvo em: {results['model_dir']}")
    print(f"Metricas salvas em: {results['metrics_path']}")
    print(f"Teste accuracy: {results['test']['accuracy']:.4f}")
    print(f"Teste f1-score: {results['test']['f1_score']:.4f}")


if __name__ == "__main__":
    main()
