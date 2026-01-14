"""
AWS Lambda - Coleta de Dados Climáticos
Coleta dados da API Tomorrow.io e salva no S3 (Camada Bronze)
"""

import boto3
import urllib.request
import json
import os
import datetime

# --- Variáveis de Configuração (Variáveis de Ambiente) ---
API_KEY = os.environ['TOMORROW_IO_API_KEY']
BUCKET_NAME = os.environ['S3_BUCKET_NAME']
LOCATION = os.environ['LOCATION_LAT_LON']
FIELDS = "temperature,humidity,precipitationProbability,windSpeed"

# Cliente S3
s3 = boto3.client('s3')

def lambda_handler(event, context):
    """
    Função principal da Lambda.
    1. Chama a API da Tomorrow.io
    2. Salva o resultado JSON bruto no S3 (Camada Bronze)
    """
    
    # 1. Obter data/hora atual em UTC
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    
    # 2. Montar URL da API
    url = (
        f"https://api.tomorrow.io/v4/weather/realtime"
        f"?location={LOCATION}"
        f"&fields={FIELDS}"
        f"&units=metric"
        f"&apikey={API_KEY}"
    )

    print(f"Chamando API: {url.replace(API_KEY, '***REDACTED***')}")

    # 3. Chamar a API
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            data = json.loads(response.read().decode())
        
        if 'code' in data:
            print(f"Erro retornado pela API: {data}")
            raise Exception(f"Erro da API tomorrow.io: {data.get('message', 'Erro desconhecido')}")

    except Exception as e:
        print(f"Erro ao chamar a API: {e}")
        raise e

    print("Dados recebidos com sucesso da API.")

    # 4. Definir caminho no S3 (Particionamento)
    s3_path = (
        f"bronze/ano={now_utc.strftime('%Y')}/"
        f"mes={now_utc.strftime('%m')}/"
        f"dia={now_utc.strftime('%d')}/"
        f"hora={now_utc.strftime('%H')}/"
        f"data_{now_utc.strftime('%Y-%m-%dT%H-%M-%SZ')}.json"
    )
    
    print(f"Salvando dados em: s3://{BUCKET_NAME}/{s3_path}")

    # 5. Salvar JSON no S3
    try:
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=s3_path,
            Body=json.dumps(data, indent=2),
            ContentType='application/json',
            Metadata={
                'source': 'tomorrow.io',
                'location': LOCATION,
                'collected_at': now_utc.isoformat()
            }
        )
    except Exception as e:
        print(f"Erro ao salvar no S3: {e}")
        raise e

    return {
        'statusCode': 200,
        'body': json.dumps(f'Dado salvo com sucesso em {s3_path}')
    }
