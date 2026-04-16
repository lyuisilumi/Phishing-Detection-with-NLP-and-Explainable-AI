from pathlib import Path
import pandas as pd
import re
from features import ManipulationTacticExtractor


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"

ETHAN_DIR = DATA_RAW / "ethan"
NASER_DIR = DATA_RAW / "naser"

OUTPUT_FILE = DATA_PROCESSED / "emails_unificados.csv"


def clean_text(text: str) -> str:
    # Early Return em validação de nulos
    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)             # remove HTML
    text = re.sub(r"http\S+|www\.\S+", " <URL> ", text) # substitui links por token NLP (Crucial para Phishing)
    text = re.sub(r"\s+", " ", text)                 # remove espaços repetidos
    return text.strip()


def normalize_label(value) -> int | None:
    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    phishing_terms = {
        "phishing", "phishing email", "spam", "fraud", "malicious", "1", "true"
    }
    legit_terms = {
        "safe", "safe email", "legitimate", "ham", "0", "false", "benign"
    }

    if value in phishing_terms:
        return 1
    if value in legit_terms:
        return 0

    return None


def find_text_column(columns):
    for col in columns:
        c = col.strip().lower()
        if "text" in c or "body" in c or "email" in c or "message" in c:
            return col
    return None


def find_label_column(columns):
    for col in columns:
        c = col.strip().lower()
        if "label" in c or "type" in c or "class" in c:
            return col
    return None


def load_ethan_dataset() -> pd.DataFrame:
    file_path = ETHAN_DIR / "email_phishing_data.csv"
    df = pd.read_csv(file_path)

    df.columns = [c.strip() for c in df.columns]

    text_col = find_text_column(df.columns)
    label_col = find_label_column(df.columns)

    if not text_col or not label_col:
        raise ValueError(
            f"[ETHAN] Não foi possível identificar colunas. Colunas encontradas: {list(df.columns)}"
        )

    result = pd.DataFrame({
        "text": df[text_col].apply(clean_text),
        "label": df[label_col].apply(normalize_label),
        "source": "ethan"
    })

    return result


def load_naser_file(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df.columns = [c.strip() for c in df.columns]

    text_col = find_text_column(df.columns)
    label_col = find_label_column(df.columns)

    if not text_col or not label_col:
        raise ValueError(
            f"[NASER - {file_path.name}] Não foi possível identificar colunas. Colunas encontradas: {list(df.columns)}"
        )

    result = pd.DataFrame({
        "text": df[text_col].apply(clean_text),
        "label": df[label_col].apply(normalize_label),
        "source": file_path.stem
    })

    return result


def load_all_naser_datasets() -> pd.DataFrame:
    files = [
        "CEAS_08.csv",
        "Enron.csv",
        "Ling.csv",
        "Nazario.csv",
        "Nigerian_Fraud.csv",
        "SpamAssasin.csv",
        "phishing_email.csv",
    ]

    frames = []

    for file_name in files:
        file_path = NASER_DIR / file_name
        if not file_path.exists():
            print(f"[AVISO] Arquivo não encontrado: {file_path}")
            continue

        try:
            df_file = load_naser_file(file_path)
            frames.append(df_file)
            print(f"[OK] {file_name}: {len(df_file)} linhas")
        except Exception as e:
            print(f"[ERRO] {file_name}: {e}")

    if not frames:
        raise ValueError("Nenhum dataset do conjunto Naser foi carregado com sucesso.")

    return pd.concat(frames, ignore_index=True)


def build_unified_dataset() -> pd.DataFrame:
    frames = []

    ethan_df = load_ethan_dataset()
    print(f"[OK] Ethan: {len(ethan_df)} linhas")
    frames.append(ethan_df)

    naser_df = load_all_naser_datasets()
    print(f"[OK] Naser total: {len(naser_df)} linhas")
    frames.append(naser_df)

    df = pd.concat(frames, ignore_index=True)

    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.len() > 0]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    df["label"] = df["label"].astype(int)

    return df


def save_dataset(df: pd.DataFrame):
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    print(f"\n[SUCESSO] Dataset unificado salvo em: {OUTPUT_FILE}")
    print(f"[INFO] Total final: {len(df)} linhas")
    print("[INFO] Distribuição de classes:")
    print(df["label"].value_counts())


if __name__ == "__main__":
    df_final = build_unified_dataset()
    
    # Aplica o léxico e integra as novas colunas
    df_enriched = ManipulationTacticExtractor.process_dataframe(df_final)
    
    save_dataset(df_enriched)