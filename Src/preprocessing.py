import pandas as pd
import re
import unicodedata
from pathlib import Path

# Paths definitions
BASE_DIR = Path(__file__).resolve().parent.parent
NASER_DIR = BASE_DIR / "Data" /"Raw" / "Naser"
PROCESSED_DIR = BASE_DIR / "Data" / "Processed"
OUTPUT_FILE = PROCESSED_DIR / "naser_unificado.csv"

def clean_text(text: str) -> str:
    """Limpeza avançada de texto: remove ruídos estruturais, spam genérico e newsletters."""
    from collections import defaultdict
    
    if pd.isna(text):
        return ""
    
    text_str = str(text).lower()
    
    # ==========================================
    # FILTROS DE EXCLUSÃO COMPLETA (Early Return)
    # ==========================================
    
    # 5. Alta densidade de links (> 5 links) -> remover completamente
    links_count = len(re.findall(r'(?:http[s]?://|www\.)\S+', text_str))
    if links_count > 5:
        return ""
        
    # 4. Spam genérico de baixa qualidade -> remover completamente
    strong_spam = [r'\berectile\b', r'\bsexual\b', r'\bintimate\b', r'increase size']
    weak_spam = [r'\bdating\b', r'\bage\b', r'\bsingle\b', r'\bperformance\b']
    
    if any(re.search(p, text_str) for p in strong_spam):
        return ""
    if sum(1 for p in weak_spam if re.search(p, text_str)) >= 2:
        return ""
        
    # 3 e 8. Emails estruturados (Listas longas e Newsletters) -> remover completamente
    if len(re.findall(r'\b\d+[\.\)]\s', text_str)) > 10 and links_count > 2:
        return ""
        
    newsletter_patterns = [
        r'unsubscribe',
        r'all rights reserved',
        r'privacy',
        r'manage your settings'
    ]

    if any(re.search(p, text_str) for p in newsletter_patterns) and links_count > 2:
        return ""
    
    # remover threads de email
    text_str = re.sub(r'on .* wrote:.*', ' ', text_str)

    # remover citações (>)
    text_str = re.sub(r'>+.*', ' ', text_str)

    # remover headers tipo from:, subject:, date:
    text_str = re.sub(r'(from|subject|date):.*', ' ', text_str)

    # cortar emails muito grandes (ex: mailing list)
    if len(text_str.split()) > 400:
        text_str = ' '.join(text_str.split()[:200])

    # ==========================================
    # REMOÇÃO DE TRECHOS (Replace/Regex)
    # ==========================================
    
    # remover URLs
    text_str = re.sub(r'(?:http[s]?://|www\.)\S+', ' ', text_str)
    
    phrases_to_remove = [
        "unsubscribe", "manage your settings", "privacy", 
        "all rights reserved", "click here", "view online", 
        "email preferences", "newsletter"
    ]
    for phrase in phrases_to_remove:
        text_str = text_str.replace(phrase, " ")
        
    text_str = re.sub(r'\b[a-z0-9-]+\.(com|org|net|info|biz)\b', ' DOMAIN ', text_str)
    
    text_str = re.sub(r'\btop\s*\d+\b', ' ', text_str)
    
    text_str = re.sub(r'[-=_]{3,}', ' ', text_str)
    
    text_str = unicodedata.normalize('NFKD', text_str).encode('ASCII', 'ignore').decode('utf-8')
    text_str = re.sub(r'[^\w\s.,!?\'"/:;-]', ' ', text_str)
    
    # limitar repetição
    words = text_str.split()
    word_counts = defaultdict(int)
    limited_words = []
    
    for w in words:
        word_counts[w] += 1
        if word_counts[w] <= 10:
            limited_words.append(w)
            
    text_str = ' '.join(limited_words)
     
    if len(text_str.split()) < 5:
        return ""
    
    text_str = re.sub(r'\s+', ' ', text_str).strip()
    
    return text_str

def normalize_label(value) -> int | None:
    """Normaliza as labels para 1 (phishing/spam) ou 0 (legítimo)."""
    if pd.isna(value):
        return None
        
    if isinstance(value, (int, float)):
        if value >= 1:
            return 1
        elif value == 0:
            return 0
            
    value_str = str(value).strip().lower()
    
    phishing_terms = {
        "phishing", "phishing email", "spam", "fraud", "malicious", "1", "true"
    }
    legit_terms = {
        "safe", "safe email", "legitimate", "ham", "0", "false", "benign"
    }
    # Match exato
    if value_str in phishing_terms:
        return 1
    if value_str in legit_terms:
        return 0
        
    # Match de palavras
    words = set(re.findall(r'\w+', value_str))
    if words.intersection(phishing_terms):
        return 1
    if words.intersection(legit_terms):
        return 0
        
    # Numérico textual
    try:
        val_num = float(value_str)
        if val_num >= 1:
            return 1
        elif val_num == 0:
            return 0
    except ValueError:
        pass
        
    return None

def find_text_column(columns):
    priorities = ["body", "text", "message", "content", "email"]
    # 1. Match exato
    for p in priorities:
        for c in columns:
            if p == c:
                return c
    # 2. Match parcial
    for p in priorities:
        for c in columns:
            if p in c and not any(avoid in c for avoid in ['id', 'date', 'time', 'subject']):
                return c
    return None

def find_label_column(columns):
    targets = ["label", "class", "category", "spam", "phishing", "type", "target"]
    # 1. Match exato
    for t in targets:
        for c in columns:
            if t == c:
                return c
    # 2. Match parcial
    for t in targets:
        for c in columns:
            if t in c:
                return c
    return None

def find_subject_column(columns):
    for c in columns:
        if "subject" in c:
            return c
    return None

def process_file(file_path: Path) -> pd.DataFrame | None:
    encodings = ['utf-8', 'latin-1', 'cp1252']
    df = None
    
    for enc in encodings:
        try:
            # Tenta ler com diferentes encodings
            df = pd.read_csv(file_path, encoding=enc, low_memory=False, on_bad_lines='skip')
            break
        except Exception:
            continue
            
    if df is None:
        print(f"[ERRO] Falha ao ler ou formato inválido: {file_path.name}")
        return None
        
    # Padronização de colunas (lowercase, sem espaços extras)
    df.columns = [re.sub(r'\s+', '', str(c).strip().lower()) for c in df.columns]
    
    text_col = find_text_column(df.columns)
    label_col = find_label_column(df.columns)
    subject_col = find_subject_column(df.columns)
    
    if not text_col or not label_col:
        print(f"[AVISO] Colunas text/label não encontradas em {file_path.name}. Encontradas: {list(df.columns)}")
        return None
        
    # Concatena subject e body se existir subject e for diferente da coluna de texto
    if subject_col and subject_col != text_col:
        df["_unified_text"] = df[subject_col].fillna("").astype(str) + " " + df[text_col].fillna("").astype(str)
    else:
        df["_unified_text"] = df[text_col].fillna("").astype(str)
        
    result = pd.DataFrame()
    result["text"] = df["_unified_text"].apply(clean_text)
    result["label"] = df[label_col].apply(normalize_label)
    result["source"] = file_path.name
    result["channel"] = "email"
    
    return result

def main():
    if not NASER_DIR.exists():
        print(f"[ERRO] Diretório não encontrado: {NASER_DIR}")
        print("Certifique-se de que a pasta Raw/naser/ existe na raiz do projeto.")
        return
        
    frames = []
    
    print("[INFO] Iniciando leitura dos arquivos em Raw/naser/...")
    
    for file_path in NASER_DIR.glob("*.csv"):
        # Processar apenas os arquivos solicitados
        target_files = ["Enron.csv", "CEAS_08.csv", "CAES_08.csv", "SpamAssasin.csv"]
        if file_path.name not in target_files:
            continue
            
        print(f"Processando: {file_path.name}...")
        df_file = process_file(file_path)
        
        if df_file is not None:
            frames.append(df_file)
            print(f"[OK] {file_path.name} processado.")
            
    if not frames:
        print("[ERRO] Nenhum dataset foi carregado com sucesso.")
        return
        
    df_final = pd.concat(frames, ignore_index=True)
    initial_len = len(df_final)
    
    # 7. Filtros Mínimos
    # Remover textos vazios gerados após limpeza
    df_final = df_final[df_final["text"].str.strip() != ""]
    
    # Remover nulos (label nulo também descarta)
    df_final = df_final.dropna(subset=["text", "label"])
    
    # Remover textos curtos (< 20 caracteres)
    df_final = df_final[df_final["text"].str.len() >= 20]
    
    # Remover duplicados pelo texto
    df_final = df_final.drop_duplicates(subset=["text"]).reset_index(drop=True)
    
    # 8. Unificação final e tipagem
    df_final["text"] = df_final["text"].astype(str)
    df_final["label"] = df_final["label"].astype(int)
    
    print(f"\n[INFO] Dataset reduzido de {initial_len} para {len(df_final)} linhas após filtros.")
    
    # 9. Saída
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")
    
    print(f"[SUCESSO] Dataset final salvo em: {OUTPUT_FILE}")
    print("\n[ESTATÍSTICAS FINAIS]")
    print(f"Distribuição de Labels (1=Phishing/Spam, 0=Legítimo):")
    print(df_final["label"].value_counts())
    print("\nFontes unificadas:")
    print(df_final["source"].value_counts())

if __name__ == "__main__":
    main()
