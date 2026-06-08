import tensorflow as tf
from tensorflow.keras import layers, models


def create_text_vectorizer(max_tokens: int = 20000, sequence_length: int = 250) -> layers.TextVectorization:
    return layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=sequence_length,
        standardize="lower_and_strip_punctuation",
    )


def build_bilstm_model(
    vectorizer: layers.TextVectorization,
    embedding_dim: int = 128,
    lstm_units: int = 64,
    dropout_rate: float = 0.3,
) -> models.Model:
    inputs = layers.Input(shape=(), dtype=tf.string, name="text")
    x = vectorizer(inputs)
    x = layers.Embedding(
        input_dim=vectorizer.vocabulary_size(),
        output_dim=embedding_dim,
        mask_zero=True,
        name="embedding",
    )(x)
    x = layers.Bidirectional(layers.LSTM(lstm_units), name="bilstm")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="bilstm_phishing_detector")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="roc_auc")],
    )
    return model
