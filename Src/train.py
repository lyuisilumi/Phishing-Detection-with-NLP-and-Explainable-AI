from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "data" / "processed" / "emails_unificados.csv"


def main():
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset processado não encontrado em: {DATASET_FILE}\n"
            f"Rode primeiro: python src/preprocessing.py"
        )

    df = pd.read_csv(DATASET_FILE)

    print("Dataset carregado com sucesso.")
    print(df.head())
    print("\nTamanho:", df.shape)
    print("\nDistribuição:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()