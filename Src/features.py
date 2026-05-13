import pandas as pd
import re
from typing import Dict, Any
from collections import Counter

class FeatureExtractor:
    """
    Extrator de features numéricas focadas em Engenharia Social e NLP para Phishing.
    Atende ao princípio de Clean Code encapsulando a lógica e usando early returns.
    """
    
    # Léxicos centralizados
    LEXICONS = {
        "urgency": ["urgent", "immediately", "now", "asap", "action required", "deadline"],
        "fear": ["suspended", "blocked", "restricted", "compromised", "alert"],
        "authority": ["bank", "paypal", "security", "support", "account", "microsoft", "google"],
        "action": ["click", "verify", "login", "confirm", "update", "access"],
        "reward": ["won", "prize", "free", "bonus", "gift", "reward"],
        "sensitive": ["password", "credit card", "bank details", "ssn"],
        "technical": ["smtp", "server", "error", "configuration", "postfix", "imap"]
    }

    @classmethod
    def _extract_features_row(cls, text: str) -> Dict[str, Any]:
        """Extrai todas as features de uma única string."""
        features = {}
        
        # Early return para textos inválidos
        if not isinstance(text, str) or not text.strip():
            text = ""
            
        text_lower = text.lower()
        
        # 🔗 LINKS E DOMÍNIOS
        # Consideramos 'domain' literal pois o preprocessing converteu domínios para isso
        links = re.findall(r'http[s]?://|www\.|domain', text_lower)
        features['num_links'] = len(links)
        features['has_link'] = 1 if len(links) > 0 else 0
        
        domains = re.findall(r'\b[a-z0-9-]+\.(com|org|net|info|biz|edu|gov)\b|domain', text_lower)
        features['num_domains'] = len(domains)
        
        ip_urls = re.findall(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', text_lower)
        features['has_ip_url'] = 1 if len(ip_urls) > 0 else 0
        
        shortened = re.findall(r'bit\.ly|tinyurl|goo\.gl|t\.co|ow\.ly|is\.gd', text_lower)
        features['has_shortened_url'] = 1 if len(shortened) > 0 else 0
        
        # 🌐 DOMÍNIOS
        features['domain_count'] = features['num_domains']
        features['has_domain_keyword'] = 1 if (features['domain_count'] > 0 or "domain" in text_lower or "website" in text_lower) else 0
        
        # LÉXICOS (Engenharia Social)
        for category, words in cls.LEXICONS.items():
            count = 0
            for w in words:
                count += len(re.findall(rf'\b{re.escape(w)}\b', text_lower))
                
            if category == "sensitive":
                features['has_sensitive_request'] = 1 if count > 0 else 0
            elif category == "technical":
                features['has_technical_terms'] = 1 if count > 0 else 0
            else:
                features[f'count_{category}_words'] = count
                features[f'has_{category}'] = 1 if count > 0 else 0
                
        # 🔤 ESTATÍSTICAS DE TEXTO
        features['text_length'] = len(text)
        words_list = text.split()
        num_words = len(words_list)
        
        features['num_words'] = num_words
        features['avg_word_length'] = (features['text_length'] / num_words) if num_words > 0 else 0.0
        features['num_unique_words'] = len(set(words_list))
        
        # 🔠 MAIÚSCULAS
        uppercase_words = [w for w in words_list if w.isupper() and any(c.isalpha() for c in w)]
        features['num_uppercase_words'] = len(uppercase_words)
        features['uppercase_ratio'] = len(uppercase_words) / num_words if num_words > 0 else 0.0
        features['has_all_caps_words'] = 1 if len(uppercase_words) > 0 else 0
        
        # ❗ PONTUAÇÃO
        features['num_exclamations'] = text.count('!')
        features['num_questions'] = text.count('?')
        features['has_many_exclamations'] = 1 if features['num_exclamations'] > 3 else 0
        
        # 🧪 COMPLEXIDADE
        features['lexical_diversity'] = features['num_unique_words'] / num_words if num_words > 0 else 0.0
        
        # 🔁 REPETIÇÃO
        if num_words > 0:
            word_counts = Counter(words_list)
            features['max_word_repetition'] = word_counts.most_common(1)[0][1]
        else:
            features['max_word_repetition'] = 0
            
        # 🧵 ESTRUTURA DE EMAIL
        features['has_reply_pattern'] = 1 if re.search(r'\bre:\s|reply', text_lower) else 0
        features['has_forward_pattern'] = 1 if re.search(r'\bfwd:\s|forwarded', text_lower) else 0
        
        # Garantir conversão estrita para numéricos (int ou float)
        for k, v in features.items():
            features[k] = float(v) if isinstance(v, float) else int(v)
                
        return features

    @classmethod
    def process_dataframe(cls, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """Processa o DataFrame, mantendo-o imutável e retornando o dataset enriquecido."""
        if text_column not in df.columns:
            raise ValueError(f"Coluna de texto '{text_column}' ausente no dataset.")
            
        if df.empty:
            return df
            
        print("[INFO] Extraindo features (isso pode levar alguns instantes)...")
        records = df[text_column].apply(cls._extract_features_row)
        features_df = pd.DataFrame.from_records(records.tolist(), index=df.index)
        
        # Preencher nulos com 0 para estabilidade do ML
        features_df = features_df.fillna(0)
        
        # Concatenar original + features
        return pd.concat([df, features_df], axis=1)
