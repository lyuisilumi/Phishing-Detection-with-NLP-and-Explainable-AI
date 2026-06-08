# Transformers

Pasta reservada para integracoes futuras com Hugging Face.

Nesta etapa, os modelos LSTM e BiLSTM usam apenas TensorFlow/Keras com
`TextVectorization` e `Embedding`.

Possiveis proximos arquivos:

- `tokenizer_hf.py`
- `train_bert.py`
- `predict_bert.py`

Escopo futuro inicial:

- `AutoTokenizer`
- tokenizacao com `padding`
- tokenizacao com `truncation`
- geracao de `input_ids`

Fora do escopo atual:

- fine-tuning de BERT
- `TFAutoModel`
- BERT + LSTM
- BERT + BiLSTM
