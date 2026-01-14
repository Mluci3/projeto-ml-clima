"""
Dashboard de Previsão de Chuva - Projeto ML Climate
Desenvolvido para o desafio acadêmico de Machine Learning
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# =============================================================================
# CONFIGURAÇÃO DA PÁGINA
# =============================================================================
st.set_page_config(
    page_title="🌧️ Previsão de Chuva - ML Climate",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CARREGAR DADOS
# =============================================================================
@st.cache_data
def load_data():
    df = pd.read_csv("data/dados_clima.csv")
    df['timestamp_utc'] = pd.to_datetime(df['timestamp_utc'])
    df['timestamp_br'] = df['timestamp_utc'] - timedelta(hours=3)  # UTC para Brasília
    df['data'] = df['timestamp_br'].dt.date
    df['chuva_binario'] = (df['precipitation_probability'] >= 50).astype(int)
    return df

df = load_data()

# =============================================================================
# MÉTRICAS DO MODELO (do arquivo JSON de treinamento)
# =============================================================================
METRICAS_MODELO = {
    "modelo": "Random Forest Classifier",
    "auc_roc": 0.9538,
    "accuracy": 0.9286,
    "precision": 0.9274,
    "recall": 0.9286,
    "f1_score": 0.9279,
    "total_registros": 1560,
    "registros_treino": 1291,
    "registros_teste": 266
}

FEATURE_IMPORTANCE = {
    "precip_lag_1h": 0.3615,
    "precip_lag_2h": 0.1495,
    "temperature": 0.0612,
    "humidity": 0.0599,
    "humid_lag_1h": 0.0534,
    "temp_lag_2h": 0.0426,
    "hora": 0.0422,
    "wind_speed": 0.0418,
    "wind_lag_1h": 0.0409,
    "humid_lag_2h": 0.0406,
    "humid_lag_3h": 0.0385,
    "temp_lag_3h": 0.0377,
    "temp_lag_1h": 0.0300
}

# =============================================================================
# SIDEBAR
# =============================================================================
st.sidebar.image("https://img.icons8.com/clouds/100/000000/rain.png", width=100)
st.sidebar.title("🌧️ ML Climate")
st.sidebar.markdown("---")

# Filtros
st.sidebar.subheader("📅 Filtros")
data_min = df['data'].min()
data_max = df['data'].max()

data_inicio = st.sidebar.date_input(
    "Data Início",
    value=data_min,
    min_value=data_min,
    max_value=data_max
)

data_fim = st.sidebar.date_input(
    "Data Fim",
    value=data_max,
    min_value=data_min,
    max_value=data_max
)

# Aplicar filtro
df_filtrado = df[(df['data'] >= data_inicio) & (df['data'] <= data_fim)]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Registros:** {len(df_filtrado):,}")
st.sidebar.markdown(f"**Período:** {data_min} a {data_max}")

# =============================================================================
# PÁGINA PRINCIPAL
# =============================================================================
st.title("🌧️ Dashboard de Previsão de Chuva")
st.markdown("**Projeto de Machine Learning** | Dados climáticos coletados via API Tomorrow.io")
st.markdown("---")

# =============================================================================
# ABAS
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Visão Geral", 
    "🤖 Modelo ML", 
    "📈 Análise Temporal",
    "🏗️ Arquitetura"
])

# =============================================================================
# TAB 1 - VISÃO GERAL
# =============================================================================
with tab1:
    st.subheader("📊 Métricas Atuais")
    
    # Cards de métricas
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            label="🌡️ Temp. Média",
            value=f"{df_filtrado['temperature'].mean():.1f}°C",
            delta=f"{df_filtrado['temperature'].iloc[-1] - df_filtrado['temperature'].mean():.1f}°C"
        )
    
    with col2:
        st.metric(
            label="💧 Umidade Média",
            value=f"{df_filtrado['humidity'].mean():.0f}%",
            delta=f"{df_filtrado['humidity'].iloc[-1] - df_filtrado['humidity'].mean():.0f}%"
        )
    
    with col3:
        st.metric(
            label="🌧️ Prob. Chuva Média",
            value=f"{df_filtrado['precipitation_probability'].mean():.1f}%"
        )
    
    with col4:
        st.metric(
            label="💨 Vento Médio",
            value=f"{df_filtrado['wind_speed'].mean():.1f} m/s"
        )
    
    with col5:
        dias_com_chuva = df_filtrado[df_filtrado['precipitation_probability'] >= 50]['data'].nunique()
        st.metric(
            label="🌧️ Dias com Chuva",
            value=f"{dias_com_chuva}"
        )
    
    st.markdown("---")
    
    # Gráficos lado a lado
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌡️ Temperatura ao Longo do Tempo")
        fig_temp = px.line(
            df_filtrado, 
            x='timestamp_br', 
            y='temperature',
            labels={'timestamp_br': 'Data/Hora', 'temperature': 'Temperatura (°C)'},
            color_discrete_sequence=['#FF6B6B']
        )
        fig_temp.update_layout(height=350)
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col2:
        st.subheader("💧 Umidade ao Longo do Tempo")
        fig_humid = px.line(
            df_filtrado, 
            x='timestamp_br', 
            y='humidity',
            labels={'timestamp_br': 'Data/Hora', 'humidity': 'Umidade (%)'},
            color_discrete_sequence=['#4ECDC4']
        )
        fig_humid.update_layout(height=350)
        st.plotly_chart(fig_humid, use_container_width=True)
    
    # Gráfico de probabilidade de chuva
    st.subheader("🌧️ Probabilidade de Chuva")
    fig_rain = px.area(
        df_filtrado,
        x='timestamp_br',
        y='precipitation_probability',
        labels={'timestamp_br': 'Data/Hora', 'precipitation_probability': 'Probabilidade (%)'},
        color_discrete_sequence=['#45B7D1']
    )
    fig_rain.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="Limiar de Chuva (50%)")
    fig_rain.update_layout(height=300)
    st.plotly_chart(fig_rain, use_container_width=True)

# =============================================================================
# TAB 2 - MODELO ML
# =============================================================================
with tab2:
    st.subheader("🤖 Modelo de Machine Learning")
    st.markdown("**Objetivo:** Prever se haverá chuva (probabilidade ≥ 50%) com base em dados climáticos históricos.")
    
    st.markdown("---")
    
    # Métricas do modelo
    st.subheader("📊 Métricas de Performance")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("🎯 Acurácia", f"{METRICAS_MODELO['accuracy']:.2%}")
    with col2:
        st.metric("📈 AUC-ROC", f"{METRICAS_MODELO['auc_roc']:.2%}")
    with col3:
        st.metric("🔍 Precisão", f"{METRICAS_MODELO['precision']:.2%}")
    with col4:
        st.metric("📋 Recall", f"{METRICAS_MODELO['recall']:.2%}")
    with col5:
        st.metric("⚖️ F1-Score", f"{METRICAS_MODELO['f1_score']:.2%}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔑 Importância das Features")
        
        # Preparar dados para o gráfico
        fi_df = pd.DataFrame({
            'Feature': list(FEATURE_IMPORTANCE.keys()),
            'Importância': list(FEATURE_IMPORTANCE.values())
        }).sort_values('Importância', ascending=True)
        
        fig_fi = px.bar(
            fi_df,
            x='Importância',
            y='Feature',
            orientation='h',
            color='Importância',
            color_continuous_scale='Blues'
        )
        fig_fi.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig_fi, use_container_width=True)
    
    with col2:
        st.subheader("📋 Detalhes do Modelo")
        
        st.markdown("""
        | Parâmetro | Valor |
        |-----------|-------|
        | **Algoritmo** | Random Forest Classifier |
        | **Número de Árvores** | 100 |
        | **Profundidade Máxima** | 10 |
        | **Registros de Treino** | 1.291 |
        | **Registros de Teste** | 266 |
        | **Total de Features** | 13 |
        """)
        
        st.markdown("---")
        
        st.subheader("💡 Insights")
        st.markdown("""
        - A **probabilidade de chuva nas horas anteriores** é o fator mais importante (51% combinado)
        - **Temperatura** e **umidade** atual têm peso moderado (~12% combinado)
        - A **hora do dia** também influencia as previsões
        - O modelo tem alta precisão em identificar eventos de chuva
        """)

# =============================================================================
# TAB 3 - ANÁLISE TEMPORAL
# =============================================================================
with tab3:
    st.subheader("📈 Análise Temporal dos Dados")
    
    # Médias por hora do dia
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🕐 Temperatura Média por Hora")
        temp_por_hora = df_filtrado.groupby('hora')['temperature'].mean().reset_index()
        fig_hora_temp = px.bar(
            temp_por_hora,
            x='hora',
            y='temperature',
            labels={'hora': 'Hora do Dia', 'temperature': 'Temperatura Média (°C)'},
            color='temperature',
            color_continuous_scale='RdYlBu_r'
        )
        fig_hora_temp.update_layout(height=350)
        st.plotly_chart(fig_hora_temp, use_container_width=True)
    
    with col2:
        st.subheader("🕐 Umidade Média por Hora")
        humid_por_hora = df_filtrado.groupby('hora')['humidity'].mean().reset_index()
        fig_hora_humid = px.bar(
            humid_por_hora,
            x='hora',
            y='humidity',
            labels={'hora': 'Hora do Dia', 'humidity': 'Umidade Média (%)'},
            color='humidity',
            color_continuous_scale='Blues'
        )
        fig_hora_humid.update_layout(height=350)
        st.plotly_chart(fig_hora_humid, use_container_width=True)
    
    # Distribuição de chuva
    st.subheader("🌧️ Distribuição da Probabilidade de Chuva")
    fig_hist = px.histogram(
        df_filtrado,
        x='precipitation_probability',
        nbins=20,
        labels={'precipitation_probability': 'Probabilidade de Chuva (%)', 'count': 'Frequência'},
        color_discrete_sequence=['#45B7D1']
    )
    fig_hist.add_vline(x=50, line_dash="dash", line_color="red", annotation_text="Limiar (50%)")
    fig_hist.update_layout(height=350)
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Correlação
    st.subheader("🔗 Correlação entre Variáveis")
    corr_cols = ['temperature', 'humidity', 'precipitation_probability', 'wind_speed']
    corr_matrix = df_filtrado[corr_cols].corr()
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        labels={'color': 'Correlação'}
    )
    fig_corr.update_layout(height=400)
    st.plotly_chart(fig_corr, use_container_width=True)

# =============================================================================
# TAB 4 - ARQUITETURA
# =============================================================================
with tab4:
    st.subheader("🏗️ Arquitetura do Projeto")
    
    st.markdown("""
    ### Pipeline de Dados
    
    ```
    ┌─────────────────────────────────────────────────────────────────────────┐
    │                        ARQUITETURA DO PROJETO                           │
    └─────────────────────────────────────────────────────────────────────────┘
    
         ┌──────────────┐         ┌──────────────┐         ┌──────────────┐
         │ Tomorrow.io  │────────▶│    Lambda    │────────▶│  S3 Bronze   │
         │     API      │  HTTP   │   (Coleta)   │  JSON   │  (Raw Data)  │
         └──────────────┘         └──────────────┘         └──────┬───────┘
                                                                  │
                                  ┌───────────────────────────────┘
                                  ▼
                           ┌──────────────┐         ┌──────────────┐
                           │  Glue Job    │────────▶│  S3 Silver   │
                           │    (ETL)     │ Parquet │ (Processed)  │
                           └──────────────┘         └──────┬───────┘
                                                           │
                                                           ▼
                           ┌──────────────┐         ┌──────────────┐
                           │  Glue Job    │────────▶│  S3 Models   │
                           │    (ML)      │  JSON   │  (Métricas)  │
                           └──────────────┘         └──────┬───────┘
                                                           │
                                                           ▼
                                                    ┌──────────────┐
                                                    │  Streamlit   │
                                                    │ (Dashboard)  │
                                                    └──────────────┘
    ```
    
    ### Componentes
    
    | Componente | Tecnologia | Função |
    |------------|------------|--------|
    | **Coleta** | AWS Lambda + Tomorrow.io API | Coleta dados climáticos a cada hora |
    | **Armazenamento** | Amazon S3 | Data Lake com camadas Bronze/Silver/Models |
    | **ETL** | AWS Glue + PySpark | Transformação e limpeza dos dados |
    | **ML** | AWS Glue + SparkML | Treinamento do modelo Random Forest |
    | **Dashboard** | Streamlit | Visualização e apresentação dos resultados |
    
    ### Fluxo de Dados
    
    1. **Coleta (Lambda):** A cada hora, coleta dados da API Tomorrow.io e salva em JSON no S3 Bronze
    2. **ETL (Glue):** Transforma JSON em Parquet, limpa dados e cria partições temporais
    3. **ML (Glue):** Treina modelo de classificação para prever probabilidade de chuva
    4. **Dashboard (Streamlit):** Apresenta dados históricos e métricas do modelo
    """)
    
    st.markdown("---")
    
    st.subheader("📁 Estrutura do Repositório")
    st.code("""
projeto-ml-clima/
├── app.py                    # Dashboard Streamlit
├── requirements.txt          # Dependências Python
├── README.md                 # Documentação do projeto
├── data/
│   └── dados_clima.csv       # Dados exportados do Athena
├── src/
│   ├── lambda_coleta.py      # Código da Lambda de coleta
│   ├── glue_etl.py           # Job Glue de ETL
│   └── glue_ml_training.py   # Job Glue de treinamento ML
├── docs/
│   └── arquitetura.md        # Documentação da arquitetura
└── images/
    └── arquitetura.png       # Diagrama da arquitetura
    """, language="text")

# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
        <p>Desenvolvido para o Desafio Acadêmico de Machine Learning</p>
        <p>Dados coletados via API Tomorrow.io | Nov/2025 - Jan/2026</p>
    </div>
    """,
    unsafe_allow_html=True
)
