# Transformers

Esta pasta concentra a etapa de modelos Transformer com Hugging Face para
classificacao binaria de emails:

- `0` = legitimo
- `1` = phishing

Nesta etapa, o objetivo e usar apenas o texto do email e o label. Features
manuais, engenharia social, `feature_engineering.py` e `features.py` ficam fora
do escopo.

## Por que usar Transformers apos LSTM e BiLSTM?

Os modelos LSTM e BiLSTM sao importantes para representar sequencias de texto,
pois processam tokens em ordem e conseguem capturar dependencias entre palavras.

Transformers sao usados depois porque representam uma evolucao em NLP. Eles usam
mecanismos de atencao para analisar diferentes partes do texto ao mesmo tempo,
permitindo capturar relacoes contextuais mais ricas entre palavras e frases.

No contexto de deteccao de phishing, isso pode ajudar o modelo a entender melhor
padroes textuais presentes no email completo, sem depender de regras manuais.

## TextVectorization/Embedding vs AutoTokenizer

Nos modelos LSTM e BiLSTM deste projeto, o texto e preparado com:

- `TextVectorization`: cria um vocabulario a partir do dataset de treino.
- `Embedding`: aprende representacoes numericas das palavras durante o treino.

Com Hugging Face, a preparacao inicial muda:

- `AutoTokenizer`: carrega o tokenizador associado a um modelo pre-treinado.
- O vocabulario ja vem do modelo escolhido, como `distilbert-base-uncased`.
- A tokenizacao segue o mesmo formato esperado pelo Transformer.

Assim, em vez de criar uma representacao textual do zero, usamos a mesma forma
de entrada para a qual o DistilBERT foi originalmente preparado.

## O que sao input_ids?

`input_ids` sao os identificadores numericos dos tokens gerados pelo tokenizador.

Cada palavra, subpalavra ou simbolo e convertido para um numero presente no
vocabulario do modelo. Esses numeros sao a entrada principal do Transformer.

Exemplo conceitual:

```text
"verify your account" -> [101, 13322, 2115, 4070, 102]
```

Os valores exatos dependem do vocabulario do tokenizador.

## O que e attention_mask?

`attention_mask` indica quais posicoes da sequencia contem tokens reais e quais
posicoes foram preenchidas artificialmente com padding.

Normalmente:

- `1` indica token real.
- `0` indica padding.

Isso ajuda o modelo a ignorar os tokens adicionados apenas para completar o
tamanho da sequencia.

## O que e padding?

`padding` e o preenchimento de sequencias menores para que elas tenham o mesmo
tamanho dentro de um lote de dados.

Emails podem ter tamanhos diferentes. Para processar varios exemplos juntos, o
modelo precisa receber sequencias com tamanho padronizado.

Neste projeto, a tokenizacao usa:

```python
padding=True
```

## O que e truncation?

`truncation` corta sequencias maiores que o tamanho maximo definido.

Nesta primeira etapa, usamos:

```python
max_length=128
truncation=True
```

Isso significa que textos tokenizados com mais de 128 tokens serao limitados aos
primeiros 128 tokens. Esse valor pode ser ajustado em experimentos futuros.

## Por que DistilBERT inicialmente?

O modelo inicial escolhido foi:

```text
distilbert-base-uncased
```

Ele foi escolhido porque e uma versao menor e mais leve do BERT, mantendo boa
capacidade de representacao textual com menor custo computacional. Isso torna o
modelo adequado para uma primeira etapa experimental em um projeto academico.

O termo `uncased` indica que o modelo nao diferencia letras maiusculas e
minusculas.

## Arquivo atual

- `tokenizer_hf.py`: carrega o dataset processado, divide em treino, validacao e
  teste, carrega o `AutoTokenizer` e gera `input_ids`, `attention_mask` e
  `labels`.
- `train_distilbert.py`: treina um DistilBERT para classificacao binaria usando
  os dados tokenizados.

## Como executar a tokenizacao

Com o ambiente virtual ativado, execute:

```powershell
python Src\transformers\tokenizer_hf.py
```

Esse comando nao salva arquivos novos. Ele apenas confirma que o dataset pode
ser carregado, dividido e tokenizado corretamente.

## Como executar o treinamento

Com o ambiente virtual ativado, execute:

```powershell
python Src\transformers\train_distilbert.py
```

Parametros opcionais:

```powershell
python Src\transformers\train_distilbert.py --epochs 3 --batch-size 16 --max-length 128
```

Na primeira execucao, o Hugging Face pode baixar o modelo e o tokenizer
`distilbert-base-uncased`. Depois disso, os arquivos ficam em cache local.

## Dataset utilizado

Por padrao, os scripts usam:

```text
Data/Processed/naser_unificado.csv
```

O CSV deve conter as colunas:

- `text`: texto do email.
- `label`: classe binaria, sendo `0` legitimo e `1` phishing.

Nenhuma feature manual e usada nesta etapa.

## Onde o modelo sera salvo

Depois do treinamento, o modelo e o tokenizer serao salvos em:

```text
Models/transformers/distilbert/
```

Essa pasta deve conter os arquivos do modelo Hugging Face, os arquivos do
tokenizer e o relatorio:

```text
Models/transformers/distilbert/metrics.json
```

## Metricas geradas

O arquivo `metrics.json` registra metricas para validacao e teste:

- `accuracy`
- `precision`
- `recall`
- `f1_score`
- `confusion_matrix`
- `loss`

A matriz de confusao segue a ordem das classes `[0, 1]`, ou seja:

```text
[[legitimos previstos como legitimos, legitimos previstos como phishing],
 [phishing previstos como legitimos, phishing previstos como phishing]]
```

## Comparacao com LSTM e BiLSTM

Para comparar os resultados, use as mesmas particoes conceituais de treino,
validacao e teste e observe principalmente:

- `accuracy`: acerto geral.
- `precision`: entre os emails previstos como phishing, quantos eram phishing.
- `recall`: entre os emails phishing reais, quantos foram detectados.
- `f1_score`: equilibrio entre precision e recall.
- matriz de confusao: erros de falso positivo e falso negativo.

Em deteccao de phishing, o `recall` da classe phishing e especialmente
importante, pois falsos negativos representam emails phishing que passaram como
legitimos.

## Escopo atual

Incluido nesta etapa:

- `AutoTokenizer`
- tokenizacao com `padding=True`
- tokenizacao com `truncation=True`
- uso de `max_length=128`
- geracao de `input_ids`
- geracao de `attention_mask`
- geracao de `labels`
- divisao em treino, validacao e teste
- treinamento de `distilbert-base-uncased`
- avaliacao em validacao e teste
- salvamento do modelo treinado
- salvamento do tokenizer
- salvamento de metricas em JSON

Fora do escopo desta etapa:

- `TFAutoModel`
- BERT + LSTM
- BERT + BiLSTM
- features manuais
- engenharia social
