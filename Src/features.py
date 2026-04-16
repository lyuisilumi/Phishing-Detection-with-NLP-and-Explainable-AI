import pandas as pd
import re
from typing import Dict, List

class ManipulationTacticExtractor:
    """
    Encapsula as regras de extração de features baseadas nas táticas 
    de engenharia social do contexto de Phishing.
    """
    
    # Dicionário de léxicos (Clean Code: centraliza as regras)
    LEXICONS: Dict[str, List[str]] = {
        "urgency": ["urgent", "immediate", "act now", "24 hours", "asap", "deadline", "expire", "action required"],
        "authority": ["admin", "security", "support", "billing", "management", "police", "legal"],
        "fear": ["suspended", "unauthorized", "compromised", "banned", "alert", "warning", "breach", "locked"],
        "reward": ["winner", "prize", "lottery", "claim", "free", "bonus", "gift", "cash"],
        "trust": ["secure", "verified", "guarantee", "official", "trusted", "authentic", "safe"]
    }

    @classmethod
    def _extract_tactic_counts(cls, text: str) -> Dict[str, int]:
        """
        Calcula a frequência das táticas em uma string isolada.
        """
        # Early Return: Previne inputs nulos de gerarem exceptions no pipeline
        if not isinstance(text, str) or not text.strip():
            return {tactic: 0 for tactic in cls.LEXICONS.keys()}
            
        text_lower = text.lower()
        features: Dict[str, int] = {}
        
        for tactic, keywords in cls.LEXICONS.items():
            count = 0
            for kw in keywords:
                # Regex boundary \b garante que pegamos palavras exatas, não substrings
                matches = re.findall(rf"\b{re.escape(kw)}\b", text_lower)
                count += len(matches)
            features[tactic] = count
            
        return features
        
    @classmethod
    def process_dataframe(cls, df: pd.DataFrame, text_column: str = "text") -> pd.DataFrame:
        """
        Aplica a extração de manipuladores no set inteiro e retorna um novo DataFrame validado.
        """
        if text_column not in df.columns:
            raise ValueError(f"Coluna '{text_column}' ausente no DataFrame passado.")
            
        # Early Return: Dataset sem registros
        if df.empty:
            return df
            
        print("[INFO] Extraindo features de táticas de manipulação...")
        
        # Aplica extração linha por linha
        tactics_records = df[text_column].apply(cls._extract_tactic_counts)
        
        # Converte dicionários de volta para colunas mantendo o index original
        tactics_df = pd.DataFrame.from_records(tactics_records.tolist(), index=df.index)
        
        # Mapeia como inteiro
        tactics_df = tactics_df.astype(int)
        
        # Concatena sem sobrepor (DRY / Imutabilidade de colunas originais)
        return pd.concat([df, tactics_df], axis=1)

if __name__ == "__main__":
    # Teste Unitário Simples Local
    mock_dataset = pd.DataFrame({
        "text": ["URGENT: Your bank account is suspended.", "Hello friend!"]
    })
    
    enriched_df = ManipulationTacticExtractor.process_dataframe(mock_dataset)
    print("\n[RESULTADO MOCK]")
    print(enriched_df)
