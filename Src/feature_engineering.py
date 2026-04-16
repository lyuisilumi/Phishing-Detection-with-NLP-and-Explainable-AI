import pandas as pd
from pathlib import Path
from features import ManipulationTacticExtractor

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "emails_unificados.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "emails_features.csv"

def feature_engineering():
    """Lê o banco limpo e gera as features de engenharia social focadas no Phishing."""
    
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"[ERRO] Arquivo base indisponível em: {INPUT_FILE}\n"
             "Por favor, execute python Src/preprocessing.py primeiro."
        )

    print(f"\n[INFO] Lendo o dataset unificado: {INPUT_FILE}")
    df_base = pd.read_csv(INPUT_FILE)
    
    # Early Return em validação estrutural
    if df_base.empty:
        print("[ERRO] O dataset base está vazio abordando.")
        return

    print("[INFO] Extraindo as Features Comportamentais (Engenharia Social)...")
    # Usa a classe herdada mantendo Single Responsibility
    df_enriched = ManipulationTacticExtractor.process_dataframe(df_base)
    
    # Persiste na rede de saídas
    df_enriched.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    print(f"[SUCESSO] Dataset Híbrido Finalizado: {OUTPUT_FILE}")
    print(f"[INFO] Variáveis de Coluna Exportadas: {list(df_enriched.columns)}")

if __name__ == "__main__":
    try:
        feature_engineering()
    except Exception as e:
        print(f"[ERRO CRÍTICO CRASH]: {e}")
