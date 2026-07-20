import tensorflow as tf
from tensorflow.keras import layers, models


def create_text_vectorizer(max_tokens: int = 20000, sequence_length: int = 250) -> layers.TextVectorization:
    return layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize="lower_and_strip_punctuation",
    )


def build_lstm_model(
    vectorizer: layers.TextVectorization,
    num_social_features: int,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dropout_rate: float = 0.3,
) -> models.Model:
    """
    Arquitetura Multi-Input para detecção de Phishing.
    
    Aceita duas entradas:
    1. text_input: O texto cru do email (String).
    2. social_input: Vetor de features de engenharia social extraídas (Ex: urgência, links, maiúsculas).
    """
    # ==========================================
    # ENTRADA 1: PROCESSAMENTO TEXTUAL (NLP)
    # ==========================================
    text_input = layers.Input(shape=(), dtype=tf.string, name="text_input")
    
    # Vetorização (conversão de palavras para índices inteiros)
    x_text = vectorizer(text_input)
    
    # Camada de Embedding (representação vetorial densa das palavras)
    # O parâmetro mask_zero=True ignora os preenchimentos de padding nas frases mais curtas
    x_text = layers.Embedding(
        input_dim=vectorizer.vocabulary_size(),
        output_dim=embedding_dim,
        mask_zero=True,
        name="embedding",
    )(x_text)
    
    # LSTM para extrair o contexto sequencial e semântico implícito do texto
    x_text = layers.LSTM(lstm_units, name="lstm")(x_text)
    x_text = layers.Dropout(dropout_rate)(x_text)

    # ==========================================
    # ENTRADA 2: PROCESSAMENTO DE ENGENHARIA SOCIAL
    # ==========================================
    social_input = layers.Input(shape=(num_social_features,), dtype=tf.float32, name="social_input")
    
    # Camadas Dense para processar e extrair padrões das variáveis numéricas explícitas
    x_social = layers.Dense(32, activation="relu", name="social_dense_1")(social_input)
    x_social = layers.Dropout(dropout_rate)(x_social)
    x_social = layers.Dense(16, activation="relu", name="social_dense_2")(x_social)

    # ==========================================
    # FUSÃO MULTI-INPUT (PONTO CHAVE PARA A DEFESA DO TCC)
    # ==========================================
    # Aqui unimos o conhecimento textual implícito (saída da rede recorrente LSTM)
    # com os indicadores comportamentais explícitos extraídos do e-mail (saída da rede Dense).
    # A concatenação cria um vetor representativo unificado contendo ambos os eixos.
    fused = layers.concatenate([x_text, x_social], name="fusion_layer")
    
    # Camada densa pós-fusão para aprender correlações entre texto e engenharia social
    x_fused = layers.Dense(32, activation="relu", name="fused_dense")(fused)
    x_fused = layers.Dropout(dropout_rate)(x_fused)
    
    # Saída final com ativação Sigmoid (classificação binária: Legítimo vs Phishing)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x_fused)

    model = models.Model(
        inputs=[text_input, social_input], 
        outputs=outputs, 
        name="lstm_social_phishing_detector"
    )
    
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="roc_auc")],
    )
    return model
