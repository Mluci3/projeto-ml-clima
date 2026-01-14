"""
AWS Glue Job - ETL Bronze para Silver
Transforma dados JSON brutos em Parquet particionado
"""

import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql.functions import col, from_utc_timestamp, year, month, dayofmonth, hour
from awsglue.dynamicframe import DynamicFrame

# --- Inicialização ---
args = getResolvedOptions(sys.argv, ["JOB_NAME"])
sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
job = Job(glueContext)
job.init(args["JOB_NAME"], args)

# --- Configurações ---
S3_BUCKET_NAME = "maria-datalake-tomorrow-io-2025"

# =============================================================================
# 1. EXTRACT - Ler dados do Bronze
# =============================================================================
print("Lendo dados da camada Bronze...")

bronze_dynamic_frame = glueContext.create_dynamic_frame.from_catalog(
    database="tomorrow_io_db",
    table_name="bronze_bronze",
    transformation_ctx="bronze_dynamic_frame"
)

if bronze_dynamic_frame.count() == 0:
    print("Nenhum dado novo para processar.")
    job.commit()
    sys.exit()

bronze_df = bronze_dynamic_frame.toDF()
print(f"Novos dados lidos. Contagem: {bronze_df.count()}")

# =============================================================================
# 2. TRANSFORM - Flatten e limpeza
# =============================================================================
print("Iniciando transformação (flatten)...")

# Extrair valores do struct (API retorna {double, int})
flattened_df = bronze_df.select(
    col("data.time").alias("timestamp_utc"),
    col("data.values.temperature.double").alias("temperature"),
    col("data.values.humidity").alias("humidity"),
    col("data.values.precipitationProbability").alias("precipitation_probability"),
    col("data.values.windSpeed.double").alias("wind_speed")
)

# Criar colunas de partição (horário de São Paulo)
print("Criando colunas de partição baseadas em America/Sao_Paulo...")

partitioned_df = flattened_df.withColumn(
    "timestamp_sao_paulo", from_utc_timestamp(col("timestamp_utc"), "America/Sao_Paulo")
).withColumn(
    "ano", year(col("timestamp_sao_paulo"))
).withColumn(
    "mes", month(col("timestamp_sao_paulo"))
).withColumn(
    "dia", dayofmonth(col("timestamp_sao_paulo"))
).withColumn(
    "hora", hour(col("timestamp_sao_paulo"))
)

# Remover coluna temporária
final_df = partitioned_df.drop("timestamp_sao_paulo")

print("Transformação concluída.")
final_df.printSchema()

# =============================================================================
# 3. LOAD - Salvar no Silver
# =============================================================================
silver_path = f"s3://{S3_BUCKET_NAME}/silver/"
print(f"Salvando dados em Parquet em: {silver_path}")

silver_dynamic_frame = DynamicFrame.fromDF(final_df, glueContext, "silver_dynamic_frame")

glueContext.write_dynamic_frame.from_options(
    frame=silver_dynamic_frame,
    connection_type="s3",
    connection_options={
        "path": silver_path,
        "partitionKeys": ["ano", "mes", "dia", "hora"]
    },
    format="parquet",
    transformation_ctx="silver_sink"
)

# --- Finalização ---
job.commit()
print("Job concluído com sucesso.")
