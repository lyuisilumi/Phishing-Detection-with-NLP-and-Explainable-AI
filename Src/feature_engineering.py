import pandas as pd
from pathlib import Path
from features import FeatureExtractor

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "Data" / "Processed" / "naser_unificado.csv"
OUTPUT_FILE = BASE_DIR / "Data" / "Processed" / "naser_features.csv"

def feature_engineering():
    """Lê o banco limpo e gera as features numéricas de engenharia social focadas no Phishing."""
    
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"[ERRO] Arquivo base indisponível em: {INPUT_FILE}\n"
             "Por favor, certifique-se de executar o pipeline de preprocessing antes."
        )

    print(f"\n[INFO] Lendo o dataset unificado: {INPUT_FILE}")
    df_base = pd.read_csv(INPUT_FILE)
    
    # Early Return em validação estrutural
    if df_base.empty:
        print("[ERRO] O dataset base está vazio.")
        return

    # Extrai as Features (Imutabilidade via processo que retorna novo DataFrame)
    df_enriched = FeatureExtractor.process_dataframe(df_base)
    
    # Identificar apenas as novas features
    feature_cols = [c for c in df_enriched.columns if c not in df_base.columns]
    
    # Sanitização extra: garante zero nulos e formatação estrita
    df_enriched[feature_cols] = df_enriched[feature_cols].fillna(0)
    
    # Validações Finais antes de Salvar
    print("\n================== VALIDAÇÃO FINAL ==================")
    print(f"[*] Colunas geradas: {len(feature_cols)}")
    print(f"[*] Shape final do dataset: {df_enriched.shape}")
    print(f"[*] Total de Nulos nas features: {df_enriched[feature_cols].isnull().sum().sum()}")
    
    if "label" in df_enriched.columns:
        print(f"\n[*] Distribuição da coluna 'label':")
        print(df_enriched["label"].value_counts().to_string())
    print("=====================================================")
    
    # Persiste o resultado
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_enriched.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    print(f"\n[SUCESSO] Dataset Híbrido Finalizado: {OUTPUT_FILE}")

if __name__ == "__main__":
    try:
        feature_engineering()
    except Exception as e:
        print(f"[ERRO CRÍTICO CRASH]: {e}")
