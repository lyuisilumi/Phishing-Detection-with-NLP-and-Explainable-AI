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
    
    # Reordenação e categorização lógica das colunas ("cada coisa no seu lugar")
    base_cols = list(df_base.columns)
    
    social_engineering_lexicons = [
        "count_urgency_words", "has_urgency",
        "count_fear_words", "has_fear",
        "count_authority_words", "has_authority",
        "count_action_words", "has_action",
        "count_reward_words", "has_reward",
        "has_sensitive_request",
        "has_technical_terms"
    ]
    
    url_domain_features = [
        "num_links", "has_link",
        "num_domains", "domain_count", "has_domain_keyword",
        "has_ip_url",
        "has_shortened_url"
    ]
    
    structural_features = [
        "num_words", "text_length", "avg_word_length", "num_unique_words",
        "num_uppercase_words", "uppercase_ratio", "has_all_caps_words",
        "num_exclamations", "num_questions", "has_many_exclamations",
        "lexical_diversity", "max_word_repetition"
    ]
    
    email_pattern_features = [
        "has_reply_pattern", "has_forward_pattern"
    ]
    
    # Concatena os grupos na sequência lógica exigida
    logical_column_order = (
        base_cols +
        social_engineering_lexicons +
        url_domain_features +
        structural_features +
        email_pattern_features
    )
    
    # Filtra colunas reais para evitar KeyError se houver alguma discrepância futura
    final_cols = [col for col in logical_column_order if col in df_enriched.columns]
    
    # Garante que nenhuma coluna do DataFrame seja descartada silenciosamente
    unmapped_cols = [col for col in df_enriched.columns if col not in final_cols]
    if unmapped_cols:
        print(f"[AVISO] Colunas extras identificadas e movidas ao fim do dataset: {unmapped_cols}")
        final_cols.extend(unmapped_cols)
        
    df_enriched = df_enriched[final_cols]

    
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
