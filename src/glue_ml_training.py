import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job

from pyspark.sql.functions import col, when, lag, avg, lit, current_timestamp
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType

from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml import Pipeline

import json
import boto3
from datetime import datetime

# --- Inicialização ---
args = getResolvedOptions(sys.argv, ["JOB_NAME"])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

# --- Configurações ---
S3_BUCKET_NAME = "maria-datalake-tomorrow-io-2025"
SILVER_PATH = f"s3://{S3_BUCKET_NAME}/silver/"
MODELS_PATH = f"s3://{S3_BUCKET_NAME}/models/"

print("=" * 60)
print("INÍCIO DO TREINAMENTO DO MODELO ML")
print("=" * 60)

# =============================================================================
# 1. EXTRACT - Ler dados do Silver
# =============================================================================
print("\n[1/6] Lendo dados da camada Silver...")

silver_df = spark.read.parquet(SILVER_PATH)
total_registros = silver_df.count()
print(f"Total de registros carregados: {total_registros}")

# =============================================================================
# 2. TRANSFORM - Preparar dados para ML
# =============================================================================
print("\n[2/6] Preparando dados para ML...")

# 2.1 Tratar valores nulos (preencher com média)
print("  - Tratando valores nulos...")

# Calcular médias
medias = silver_df.select(
    avg("temperature").alias("temp_media"),
    avg("wind_speed").alias("wind_media")
).collect()[0]

# Preencher nulos
df_clean = silver_df.fillna({
    "temperature": medias["temp_media"],
    "wind_speed": medias["wind_media"]
})

# 2.2 Criar target binário (chuva >= 50% = 1, senão = 0)
print("  - Criando variável target (chuva sim/não)...")
df_clean = df_clean.withColumn(
    "target_chuva",
    when(col("precipitation_probability") >= 50, 1.0).otherwise(0.0)
)

# 2.3 Ordenar por timestamp para criar features de lag
print("  - Ordenando dados por timestamp...")
df_ordered = df_clean.orderBy("timestamp_utc")

# 2.4 Criar features de lag (valores das últimas 1, 2 e 3 horas)
print("  - Criando features de lag (histórico de horas anteriores)...")

# Definir janela ordenada por timestamp
window_spec = Window.orderBy("timestamp_utc")

df_features = df_ordered \
    .withColumn("temp_lag_1h", lag("temperature", 1).over(window_spec)) \
    .withColumn("temp_lag_2h", lag("temperature", 2).over(window_spec)) \
    .withColumn("temp_lag_3h", lag("temperature", 3).over(window_spec)) \
    .withColumn("humid_lag_1h", lag("humidity", 1).over(window_spec)) \
    .withColumn("humid_lag_2h", lag("humidity", 2).over(window_spec)) \
    .withColumn("humid_lag_3h", lag("humidity", 3).over(window_spec)) \
    .withColumn("wind_lag_1h", lag("wind_speed", 1).over(window_spec)) \
    .withColumn("precip_lag_1h", lag("precipitation_probability", 1).over(window_spec)) \
    .withColumn("precip_lag_2h", lag("precipitation_probability", 2).over(window_spec))

# 2.5 Remover linhas com nulos nas features de lag (primeiras 3 linhas)
print("  - Removendo registros sem histórico suficiente...")
df_final = df_features.dropna(subset=[
    "temp_lag_1h", "temp_lag_2h", "temp_lag_3h",
    "humid_lag_1h", "humid_lag_2h", "humid_lag_3h",
    "wind_lag_1h", "precip_lag_1h", "precip_lag_2h"
])

registros_para_treino = df_final.count()
print(f"  - Registros disponíveis para treino: {registros_para_treino}")

# Verificar distribuição do target
print("\n  - Distribuição do target:")
df_final.groupBy("target_chuva").count().show()

# =============================================================================
# 3. FEATURE ENGINEERING - Montar vetor de features
# =============================================================================
print("\n[3/6] Montando vetor de features...")

# Lista de features para o modelo
feature_columns = [
    "temperature",
    "humidity", 
    "wind_speed",
    "temp_lag_1h",
    "temp_lag_2h", 
    "temp_lag_3h",
    "humid_lag_1h",
    "humid_lag_2h",
    "humid_lag_3h",
    "wind_lag_1h",
    "precip_lag_1h",
    "precip_lag_2h",
    "hora"  # Hora do dia pode influenciar padrões de chuva
]

print(f"  - Features utilizadas: {feature_columns}")

# Criar VectorAssembler
assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="features",
    handleInvalid="skip"
)

# =============================================================================
# 4. SPLIT - Dividir dados em treino e teste
# =============================================================================
print("\n[4/6] Dividindo dados em treino (80%) e teste (20%)...")

# Split estratificado
train_df, test_df = df_final.randomSplit([0.8, 0.2], seed=42)

print(f"  - Registros de treino: {train_df.count()}")
print(f"  - Registros de teste: {test_df.count()}")

# =============================================================================
# 5. TRAIN - Treinar modelo Random Forest
# =============================================================================
print("\n[5/6] Treinando modelo Random Forest...")

# Configurar Random Forest
rf = RandomForestClassifier(
    labelCol="target_chuva",
    featuresCol="features",
    numTrees=100,
    maxDepth=10,
    seed=42
)

# Criar Pipeline
pipeline = Pipeline(stages=[assembler, rf])

# Treinar modelo
print("  - Treinando... (pode levar alguns minutos)")
model = pipeline.fit(train_df)

print("  - Modelo treinado com sucesso!")

# =============================================================================
# 6. EVALUATE - Avaliar modelo
# =============================================================================
print("\n[6/6] Avaliando modelo...")

# Fazer previsões no conjunto de teste
predictions = model.transform(test_df)

# Avaliador binário (AUC-ROC)
binary_evaluator = BinaryClassificationEvaluator(
    labelCol="target_chuva",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

# Avaliador multiclasse (Acurácia, Precisão, Recall)
multi_evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="target_chuva",
    predictionCol="prediction",
    metricName="accuracy"
)

multi_evaluator_prec = MulticlassClassificationEvaluator(
    labelCol="target_chuva",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

multi_evaluator_rec = MulticlassClassificationEvaluator(
    labelCol="target_chuva",
    predictionCol="prediction",
    metricName="weightedRecall"
)

multi_evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="target_chuva",
    predictionCol="prediction",
    metricName="f1"
)

# Calcular métricas
auc_roc = binary_evaluator.evaluate(predictions)
accuracy = multi_evaluator_acc.evaluate(predictions)
precision = multi_evaluator_prec.evaluate(predictions)
recall = multi_evaluator_rec.evaluate(predictions)
f1_score = multi_evaluator_f1.evaluate(predictions)

print("\n" + "=" * 40)
print("MÉTRICAS DO MODELO")
print("=" * 40)
print(f"  AUC-ROC:   {auc_roc:.4f}")
print(f"  Acurácia:  {accuracy:.4f}")
print(f"  Precisão:  {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1_score:.4f}")
print("=" * 40)

# Matriz de confusão
print("\nMatriz de Confusão:")
predictions.groupBy("target_chuva", "prediction").count().show()

# Feature Importance
print("\nImportância das Features:")
rf_model = model.stages[-1]  # Pega o modelo RF do pipeline
feature_importance = list(zip(feature_columns, rf_model.featureImportances.toArray()))
feature_importance_sorted = sorted(feature_importance, key=lambda x: x[1], reverse=True)
for feature, importance in feature_importance_sorted:
    print(f"  {feature}: {importance:.4f}")

# =============================================================================
# 7. SAVE - Salvar modelo e métricas
# =============================================================================
print("\n[7/7] Salvando modelo e métricas...")

# Timestamp para versionamento
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Salvar modelo
model_path = f"{MODELS_PATH}random_forest_chuva_{timestamp}"
print(f"  - Salvando modelo em: {model_path}")
model.write().overwrite().save(model_path)

# Salvar métricas como JSON
metricas = {
    "modelo": "RandomForestClassifier",
    "timestamp_treino": timestamp,
    "total_registros": total_registros,
    "registros_treino": train_df.count(),
    "registros_teste": test_df.count(),
    "features": feature_columns,
    "metricas": {
        "auc_roc": round(auc_roc, 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4)
    },
    "feature_importance": {feat: round(imp, 4) for feat, imp in feature_importance_sorted},
    "hiperparametros": {
        "numTrees": 100,
        "maxDepth": 10,
        "seed": 42
    }
}

# Salvar métricas no S3
s3 = boto3.client('s3')
metrics_key = f"models/metricas_{timestamp}.json"
s3.put_object(
    Bucket=S3_BUCKET_NAME,
    Key=metrics_key,
    Body=json.dumps(metricas, indent=2, ensure_ascii=False),
    ContentType='application/json'
)
print(f"  - Métricas salvas em: s3://{S3_BUCKET_NAME}/{metrics_key}")

# Salvar também o caminho do modelo mais recente (para uso na inferência)
latest_model_info = {
    "latest_model_path": model_path,
    "timestamp": timestamp
}
s3.put_object(
    Bucket=S3_BUCKET_NAME,
    Key="models/latest_model.json",
    Body=json.dumps(latest_model_info, indent=2),
    ContentType='application/json'
)
print(f"  - Referência do modelo mais recente salva em: s3://{S3_BUCKET_NAME}/models/latest_model.json")

# --- Finalização ---
print("\n" + "=" * 60)
print("TREINAMENTO CONCLUÍDO COM SUCESSO!")
print("=" * 60)
print(f"Modelo salvo em: {model_path}")
print(f"Acurácia: {accuracy:.2%}")
print(f"AUC-ROC: {auc_roc:.2%}")
print("=" * 60)

job.commit()
