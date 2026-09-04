from pathlib import Path
import argparse
import sys
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from model_bert_social import BertSocialModel

BASE_DIR = Path(__file__).resolve().parents[4]
DATASET_FILE = BASE_DIR / "Data" / "Processed" / "naser_features.csv"
MODELS_DIR = BASE_DIR / "Models" / "transformers"
MODEL_PATH = MODELS_DIR / "bert_social_model.pt"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
METADATA_COLUMNS = ["text", "label", "source", "channel"]

class BertSocialDataset(Dataset):
    """
    Dataset Customizado PyTorch para o modelo Multi-Input.
    """
    def __init__(self, texts: list[str], social_features: np.ndarray, labels: np.ndarray, tokenizer_name: str = "bert-base-uncased", max_length: int = 250):
        self.texts = texts
        self.social_features = social_features
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        text = str(self.texts[index])
        
        # Tokenização dinamica
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "social_features": torch.tensor(self.social_features[index], dtype=torch.float32),
            "labels": torch.tensor(self.labels[index], dtype=torch.float32)
        }

def load_dataset() -> tuple[pd.DataFrame, list[str]]:
    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Dataset nao encontrado em: {DATASET_FILE}")
    
    df = pd.read_csv(DATASET_FILE)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    
    feature_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    df[feature_cols] = df[feature_cols].fillna(0)
    
    return df, feature_cols

def evaluate_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    """Replica as metricas de avaliacao do Keras."""
    y_pred = (y_prob >= 0.5).astype(int)
    print("\n--- Resultados da Avaliacao ---")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_true, y_prob):.4f}")
    print(classification_report(y_true, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0))

def train_bert_social(
    epochs: int = 10,
    batch_size: int = 32,
    sequence_length: int = 250,
    learning_rate: float = 2e-5,
):
    torch.manual_seed(42)
    np.random.seed(42)

    # ==========================================
    # VERIFICAÇÃO DE GPU
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Executando treinamento em: {device}")

    df, feature_cols = load_dataset()
    if len(df) < 50:
        raise ValueError("Dataset insuficiente para treinamento.")

    print(f"\n[*] Total de colunas de Engenharia Social identificadas: {len(feature_cols)}")
    num_social_features = len(feature_cols)

    # Divisão estratificada usando índices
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

    # Preparar Entradas
    X_text_train = df.iloc[train_idx][TEXT_COLUMN].tolist()
    X_text_val = df.iloc[val_idx][TEXT_COLUMN].tolist()
    X_text_test = df.iloc[test_idx][TEXT_COLUMN].tolist()

    X_social_train = df.iloc[train_idx][feature_cols].to_numpy(dtype=np.float32)
    X_social_val = df.iloc[val_idx][feature_cols].to_numpy(dtype=np.float32)
    X_social_test = df.iloc[test_idx][feature_cols].to_numpy(dtype=np.float32)

    y_train = df.iloc[train_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)
    y_val = df.iloc[val_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)
    y_test = df.iloc[test_idx][LABEL_COLUMN].to_numpy(dtype=np.int32)

    # Datasets e DataLoaders
    tokenizer_name = "bert-base-uncased"
    train_ds = BertSocialDataset(X_text_train, X_social_train, y_train, tokenizer_name, sequence_length)
    val_ds = BertSocialDataset(X_text_val, X_social_val, y_val, tokenizer_name, sequence_length)
    test_ds = BertSocialDataset(X_text_test, X_social_test, y_test, tokenizer_name, sequence_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # Instanciar Modelo e Mover para GPU
    model = BertSocialModel(num_social_features=num_social_features, model_name=tokenizer_name)
    model.to(device)

    # Otimizador e Função de Perda (BCEWithLogitsLoss para logits brutos)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    best_val_loss = float('inf')
    print("\n[INFO] Iniciando treinamento do modelo Híbrido BERT...", flush=True)
    
    # Loop de Treinamento
    for epoch in range(epochs):
        model.train()
        train_losses = []
        
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for batch in train_loop:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            social_input = batch["social_features"].to(device)
            labels = batch["labels"].to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, social_input)
            loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            
            train_loop.set_postfix(loss=loss.item())
        
        # Validacao
        model.eval()
        val_losses = []
        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for batch in val_loop:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                social_input = batch["social_features"].to(device)
                labels = batch["labels"].to(device).unsqueeze(1)
                
                logits = model(input_ids, attention_mask, social_input)
                loss = criterion(logits, labels)
                val_losses.append(loss.item())
                val_loop.set_postfix(loss=loss.item())
                
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        print(f"Epoch {epoch+1}/{epochs} - loss: {avg_train_loss:.4f} - val_loss: {avg_val_loss:.4f}")
        
        # Lógica de Early Stopping / Salvar o melhor modelo
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"[*] val_loss reduziu para {best_val_loss:.4f}, salvando pesos...")

    # ==========================================
    # AVALIACAO (TESTE)
    # ==========================================
    print(f"\n[INFO] Carregando melhores pesos de {MODEL_PATH} para teste final...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            social_input = batch["social_features"].to(device)
            
            logits = model(input_ids, attention_mask, social_input)
            probs = torch.sigmoid(logits).cpu().numpy().ravel()
            all_probs.extend(probs)
    
    evaluate_metrics(y_test, np.array(all_probs))
    print(f"\n[OK] Modelo Híbrido BERT (Multi-Input) salvo em: {MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina BERT Multi-Input (Texto + Engenharia Social).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=250)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()

    train_bert_social(
        epochs=args.epochs,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        learning_rate=args.learning_rate,
    )

if __name__ == "__main__":
    main()
