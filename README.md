# 🛡️ PhishGuard XAI — Detecção de Phishing em E-mails com NLP, Transformers, Engenharia Social e Explainable AI

> **Trabalho de Conclusão de Curso (TCC) — Ciência da Computação**  
> Universidade do Oeste Paulista (Unoeste) — Presidente Prudente, SP (2026)  
> **Autor:** Luis Felipe Pereira  
> **Orientadores:** Prof. João Antonio Tafarelo Guelfi e Prof. Leandro Luiz de Almeida

---

## 📌 Motivação e Por que Este Projeto Existe

O correio eletrônico continua sendo um dos principais canais de comunicação em ambientes corporativos, acadêmicos e institucionais  e, justamente por isso, permanece como um dos vetores mais explorados em golpes digitais.

Os ataques de **phishing** evoluíram drasticamente. Hoje, mensagens fraudulentas já não dependem apenas de links obviamente maliciosos, erros grosseiros de ortografia ou domínios presentes em listas de bloqueio. Em vez disso, os atacantes constroem e-mails com linguagem natural plausível, contextualização convincente e técnicas refinadas de **engenharia social** como senso de urgência, indução ao medo, simulação de autoridade, promessas de recompensa e pedidos de ação imediata  para explorar vulnerabilidades cognitivas humanas.

Nesse cenário, mecanismos tradicionais de filtragem (regras fixas, *blacklists* e modelos estatísticos superficiais) perdem eficácia diante de ataques persuasivos modernos. Ao mesmo tempo, modelos mais avançados de Deep Learning e Transformers frequentemente operam como **"caixas-pretas"**, classificando um e-mail como malicioso sem explicar ao usuário ou ao analista de segurança *por que* aquela decisão foi tomada.

Este projeto nasceu para responder a uma pergunta central de pesquisa:

> **A incorporação explícita de estratégias de engenharia social, combinada a modelos modernos de NLP/Transformers e técnicas de Explainable AI (XAI), gera ganhos efetivos na detecção e na interpretabilidade de e-mails de phishing em comparação com abordagens textuais tradicionais?**

---

## 🎯 O que o Projeto Faz

O projeto é ao mesmo tempo um **estudo experimental comparativo** entre diferentes gerações de modelos de Inteligência Artificial para NLP e uma **aplicação funcional completa (PhishGuard XAI)** capaz de analisar e-mails em tempo real e explicar visualmente suas decisões.

Na prática, o sistema realiza quatro grandes frentes:

### 1. Comparação entre Três Gerações de Modelos de IA
O repositório implementa, treina e compara modelos em cenários de **texto puro** versus **arquiteturas híbridas (texto + 33 atributos de engenharia social)**:
- **Machine Learning Clássico (Baseline):** Vetorização TF-IDF combinada com Regressão Logística e Random Forest.
- **Deep Learning Recorrente:** Redes **LSTM** e **BiLSTM**, tanto puras quanto em arquiteturas *multi-input* fundidas com atributos numéricos de engenharia social.
- **Transformers (Representações Contextualizadas):** Fine-tuning de **DistilBERT**, **RoBERTa** e **BERT**, incluindo:
  - **Late Fusion (`DistilBERT Social` / `BERT Social`):** concatenação dos embeddings semânticos do Transformer com as 33 variáveis de engenharia social.
  - **Multi-Task Learning (`RoBERTa Multi-Task`):** arquitetura com duas cabeças de saída que classifica o e-mail como phishing/legítimo enquanto prevê simultaneamente os 33 indicadores de engenharia social.

### 2. Modelagem Explícita de Engenharia Social (33 Features)
O módulo de extração de características (`Src/features.py`) transforma padrões persuasivos e estruturais do e-mail em **33 variáveis numéricas**, agrupadas em:
- **Gatilhos psicológicos e léxicos:** urgência, medo/coerção, autoridade, indução à ação (*call-to-action*), promessa de recompensa, coleta de dados sensíveis e termos técnicos.
- **Análise de links e domínios:** quantidade de URLs, contagem de domínios, presença de IP direto na URL e uso de encurtadores.
- **Estatísticas e estrutura textual:** comprimento do texto, diversidade léxica, repetição máxima de palavras, proporção de palavras em CAIXA ALTA, excesso de exclamações/interrogações e padrões de resposta/encaminhamento.

### 3. Explicabilidade Híbrida com Explainable AI (XAI)
Mais do que retornar "Phishing" ou "Legítimo", o motor de XAI (`Src/explain.py`) torna a decisão auditável e compreensível ao combinar três camadas:
- **Saliência Neural Intrínseca (`Input × Gradient`):** calcula quais palavras nos embeddings dos Transformers ou das redes LSTM/BiLSTM tiveram maior peso matemático na decisão do modelo.
- **Destaque de Táticas de Engenharia Social (Mapeadas ao MITRE ATT&CK):** identifica e marca diretamente no corpo do e-mail os trechos associados a urgência, medo, impersonação de autoridade, indução à ação, recompensa, pedido de dados sensíveis e URLs suspeitas.
- **Análise de Anomalias de Cabeçalho:** detecta sinais como *Display Name Spoofing* (ex.: nome exibido cita um banco, mas o domínio real é divergente), uso de provedores gratuitos para mensagens supostamente corporativas, domínios *lookalike/typosquatting*, excesso de caixa alta e gatilhos de pressão no assunto.
- **Suporte Bilíngue (Inglês e Português):** embora o corpus de treinamento seja majoritariamente em inglês, o pipeline conta com detecção de idioma, léxicos bilíngues e uma ponte semântica PT → EN para manter a análise consistente em e-mails escritos em português.

### 4. Aplicação Web Interativa — PhishGuard XAI
Uma interface web completa para demonstração prática e avaliação qualitativa do sistema:
- **Simulador de Cliente de E-mail:** permite testar e-mails reais/personalizados (remetente, assunto e corpo) ou carregar cenários prontos de phishing e e-mails legítimos (em PT-BR e EN).
- **Seletor de Modelos em Tempo Real:** possibilita alternar entre **8 modelos treinados** (Transformers e Deep Learning) e comparar como cada arquitetura avalia o mesmo e-mail.
- **Dashboard de Resultados e XAI:** exibe o veredito, probabilidade de phishing, confiança, tempo de inferência, pontuação por tática de engenharia social, alertas de cabeçalho e o corpo do e-mail com os trechos suspeitos destacados e explicados.

---

## 📊 Modelos Disponíveis na Demonstração

| Modelo | Família | Arquitetura | Acurácia | Precisão | Recall | F1-Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **DistilBERT Híbrido (Late Fusion)** | Transformer | DistilBERT + 33 features de Eng. Social | **98.57%** | 98.62% | 98.52% | **98.57%** |
| **RoBERTa Baseline** | Transformer | RoBERTa-base (Texto Puro) | 98.50% | 98.05% | **98.95%** | 98.50% |
| **RoBERTa Híbrido Multi-Task** | Transformer | RoBERTa-base (Dual Head: Phishing + 33 features) | 98.42% | 98.55% | 98.30% | 98.42% |
| **DistilBERT Baseline** | Transformer | DistilBERT-base-uncased (Texto Puro) | 98.21% | 98.52% | 97.90% | 98.21% |
| **BiLSTM Híbrido** | Deep Learning | BiLSTM(64) + Dense Social (33→32→16) | 97.50% | 97.30% | 97.65% | 97.47% |
| **BiLSTM Baseline** | Deep Learning | Embedding(128) + Bidirectional LSTM(64) | 96.43% | 97.10% | 97.30% | 97.20% |
| **LSTM Híbrido** | Deep Learning | LSTM(64) + Dense Social (33→32→16) | 95.10% | 94.90% | 95.25% | 95.07% |
| **LSTM Baseline** | Deep Learning | Embedding(128) + LSTM(64) | 91.50% | 94.70% | 94.90% | 94.80% |

> *O repositório também inclui scripts de treinamento e modelos baseline clássicos (Regressão Logística e Random Forest com TF-IDF) e experimentos com BERT e DeBERTa.*

---

## 🗂️ Datasets Utilizados

Os experimentos foram conduzidos com bases públicas amplamente consolidadas na literatura de segurança da informação e detecção de phishing, unificadas e pré-processadas em `Data/Processed/`:
- **Coleção Naser (`Data/Raw/Naser/`):** `CEAS_08`, `Enron`, `Ling`, `Nazario`, `Nigerian_Fraud`, `SpamAssasin` e `phishing_email`.
- **Conjuntos processados:**
  - `Data/Processed/naser_unificado.csv`: corpus unificado de texto e rótulo binário (`0 = legítimo`, `1 = phishing`).
  - `Data/Processed/naser_features.csv`: corpus enriquecido com as 33 features de engenharia social e NLP.

---

## 🏗️ Estrutura do Projeto

```text
email_phishing/
├── Data/
│   ├── Raw/                  # Datasets brutos (Naser, Ethan)
│   └── Processed/            # Datasets unificados e enriquecidos com features
├── Models/
│   ├── classical_ml/         # Modelos clássicos (TF-IDF, Logistic Regression, Random Forest)
│   ├── deep_learning/        # Modelos LSTM e BiLSTM (.keras) e vocabulário
│   └── transformers/         # Pesos, tokenizadores e métricas (DistilBERT, RoBERTa, BERT)
├── Src/
│   ├── classical_ml/         # Treinamento e predição de modelos clássicos
│   ├── deep_learning/        # Arquiteturas LSTM e BiLSTM (texto puro e engenharia social)
│   ├── transformers/         # Arquiteturas BERT, DistilBERT, RoBERTa e DeBERTa
│   ├── preprocessing.py      # Limpeza e padronização dos textos
│   ├── features.py           # Extrator das 33 features de Engenharia Social e NLP
│   ├── explain.py            # Motor de XAI (Input×Gradient, gatilhos MITRE e anomalias)
│   ├── predict.py            # Pipeline unificado de inferência e CLI
│   └── api.py                # API REST em FastAPI
├── frontend/                 # Interface Web PhishGuard XAI (React + Vite + Tailwind CSS)
├── Notebooks/                # Notebooks de exploração e análise
├── run_demo.ps1              # Script PowerShell para subir Back-end + Front-end
├── stop_demo.ps1             # Script PowerShell para encerrar os servidores
└── requirements.txt          # Dependências Python
```

---

## 🛠️ Tecnologias Utilizadas

- **Linguagens:** Python 3.11, JavaScript (React)
- **IA / NLP / Deep Learning:** PyTorch, TensorFlow/Keras, Hugging Face Transformers, Scikit-learn, NLTK, spaCy
- **Explainable AI (XAI):** Input × Gradient Saliency, mapeamento léxico/estrutural de Engenharia Social (MITRE ATT&CK), SHAP, LIME
- **Back-end:** FastAPI, Uvicorn, Pydantic
- **Front-end:** React 18, Vite, Tailwind CSS, Lucide Icons

---

## 🚀 Como Executar o Projeto

### Pré-requisitos
- Python 3.10+ (com ambiente virtual `.venv` configurado)
- Node.js 18+ e npm

### 1. Instalar dependências

```bash
# Dependências do Back-end / IA
pip install -r requirements.txt

# Dependências do Front-end
cd frontend
npm install
cd ..
```

### 2. Iniciar a Demonstração Web (Windows / PowerShell)

Execute o script de inicialização na raiz do projeto:

```powershell
.\run_demo.ps1
```

Isso iniciará automaticamente:
- **Back-end FastAPI:** `http://127.0.0.1:8000` (documentação Swagger em `http://127.0.0.1:8000/docs`)
- **Front-end PhishGuard XAI:** `http://localhost:5173`

Para encerrar os servidores:

```powershell
.\stop_demo.ps1
```

### 3. Execução Manual (Opcional)

**Back-end:**
```bash
python Src/api.py
```

**Front-end (em outro terminal):**
```bash
cd frontend
npm run dev
```

### 4. Uso via Linha de Comando (CLI)

Você também pode testar a inferência diretamente pelo terminal sem abrir o navegador:

```bash
python Src/predict.py "URGENT: Your account has been suspended. Click http://verify-login.com to confirm your password." --sender "PayPal Security <alert@verify-login.com>" --subject "URGENT: Account Suspended" --model distilbert_social
```

---

## 🔌 Endpoints Principais da API

- `GET /api/health` — Verifica o status da API, dispositivo em uso (`cpu`/`cuda`) e modelos carregados.
- `GET /api/models` — Lista os modelos disponíveis, suas métricas e metadados das categorias de XAI.
- `POST /api/analyze` — Recebe `{ sender, subject, body, model }` e retorna veredito, probabilidades, tempo de inferência, *highlights* XAI, pontuações por tática e anomalias de cabeçalho.

---

## 📄 Licença

Este projeto está licenciado sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.
