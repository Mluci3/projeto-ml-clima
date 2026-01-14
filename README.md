# 🌧️ Projeto ML Climate - Previsão de Chuva

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://seu-app.streamlit.app)

## 📋 Descrição

Projeto de Machine Learning para previsão de chuva utilizando dados climáticos coletados em tempo real via API Tomorrow.io. O sistema utiliza um pipeline completo de dados na AWS (Lambda, S3, Glue) e um modelo Random Forest para classificação binária de eventos de chuva.

## 🎯 Objetivo

Construir um modelo de ML produtivo que:
- Coleta dados climáticos em tempo real
- Armazena em estrutura de Data Lake
- Treina modelo de previsão de chuva
- Alimenta um dashboard interativo

## 🏗️ Arquitetura

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ Tomorrow.io  │────▶│    Lambda    │────▶│  S3 Bronze   │
│     API      │     │   (Coleta)   │     │    (JSON)    │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                 │
                     ┌──────────────┐     ┌──────▼───────┐
                     │  Glue ETL    │────▶│  S3 Silver   │
                     │  (Spark)     │     │  (Parquet)   │
                     └──────────────┘     └──────┬───────┘
                                                 │
                     ┌──────────────┐     ┌──────▼───────┐
                     │  Glue ML     │────▶│  S3 Models   │
                     │  (SparkML)   │     │   (JSON)     │
                     └──────────────┘     └──────┬───────┘
                                                 │
                                          ┌──────▼───────┐
                                          │  Streamlit   │
                                          │ (Dashboard)  │
                                          └──────────────┘
```

## 📊 Métricas do Modelo

| Métrica | Valor |
|---------|-------|
| **Acurácia** | 92.86% |
| **AUC-ROC** | 95.38% |
| **Precisão** | 92.74% |
| **Recall** | 92.86% |
| **F1-Score** | 92.79% |

## 🔑 Features Utilizadas

| Feature | Importância |
|---------|-------------|
| precip_lag_1h | 36.15% |
| precip_lag_2h | 14.95% |
| temperature | 6.12% |
| humidity | 5.99% |
| humid_lag_1h | 5.34% |

## 🛠️ Tecnologias

- **Coleta:** AWS Lambda + Python
- **Armazenamento:** Amazon S3 (Data Lake)
- **ETL:** AWS Glue + PySpark
- **ML:** SparkML (Random Forest)
- **Dashboard:** Streamlit + Plotly
- **Dados:** Tomorrow.io API

## 📁 Estrutura do Projeto

```
projeto-ml-clima/
├── app.py                    # Dashboard Streamlit
├── requirements.txt          # Dependências Python
├── README.md                 # Este arquivo
├── data/
│   └── dados_clima.csv       # Dados exportados (1.560 registros)
├── src/
│   ├── lambda_coleta.py      # Lambda de coleta de dados
│   ├── glue_etl.py           # Job Glue ETL (Bronze → Silver)
│   └── glue_ml_training.py   # Job Glue de treinamento ML
└── docs/
    └── arquitetura.md        # Documentação detalhada
```

## 🚀 Como Executar

### Localmente

```bash
# Clonar repositório
git clone https://github.com/seu-usuario/projeto-ml-clima.git
cd projeto-ml-clima

# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instalar dependências
pip install -r requirements.txt

# Executar dashboard
streamlit run app.py
```

### Streamlit Cloud

1. Faça fork deste repositório
2. Acesse [share.streamlit.io](https://share.streamlit.io)
3. Conecte seu GitHub
4. Selecione o repositório e o arquivo `app.py`
5. Deploy!

## 📈 Dataset

- **Fonte:** Tomorrow.io API
- **Período:** Novembro/2025 a Janeiro/2026
- **Registros:** 1.560
- **Frequência:** Horária
- **Localização:** São Paulo, Brasil

### Variáveis

| Variável | Descrição | Unidade |
|----------|-----------|---------|
| temperature | Temperatura | °C |
| humidity | Umidade relativa | % |
| precipitation_probability | Probabilidade de chuva | % |
| wind_speed | Velocidade do vento | m/s |

## 🤖 Modelo de Machine Learning

### Algoritmo
Random Forest Classifier com 100 árvores e profundidade máxima de 10.

### Target
Classificação binária:
- **0:** Sem chuva (probabilidade < 50%)
- **1:** Com chuva (probabilidade ≥ 50%)

### Features de Lag
O modelo utiliza dados das últimas 3 horas para capturar padrões temporais:
- Temperatura (lag 1h, 2h, 3h)
- Umidade (lag 1h, 2h, 3h)
- Probabilidade de chuva (lag 1h, 2h)
- Velocidade do vento (lag 1h)

## 📹 Vídeo de Apresentação

[Link para o vídeo no YouTube](https://youtube.com/seu-video)

## 👤 Autor

**Maria** - Desenvolvido para o Desafio Acadêmico de Machine Learning

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
