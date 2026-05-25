import sys
import os
from datetime import datetime, timedelta

# Ensure src is in pythonpath
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.pipeline.steps import run_generation_step, run_validation_step, run_training_step

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
    
    default_args = {
        'owner': 'confidential-ner',
        'depends_on_past': False,
        'start_date': datetime(2026, 1, 1),
        'retries': 1,
        'retry_delay': timedelta(minutes=5),
    }

    dag = DAG(
        'ner_training_pipeline',
        default_args=default_args,
        description='A simple training pipeline DAG',
        schedule_interval=timedelta(days=1),
        catchup=False
    )

    def generate_task(**kwargs):
        return run_generation_step(volume=100, output_path="data/raw/synthetic_data.parquet")

    def validate_task(**kwargs):
        ti = kwargs['ti']
        data_path = ti.xcom_pull(task_ids='generate_data')
        return run_validation_step(data_path)

    def train_task(**kwargs):
        ti = kwargs['ti']
        data_path = ti.xcom_pull(task_ids='validate_data')
        run_training_step(data_path, "distilbert-base-uncased", 3)

    t1 = PythonOperator(
        task_id='generate_data',
        python_callable=generate_task,
        dag=dag,
    )

    t2 = PythonOperator(
        task_id='validate_data',
        python_callable=validate_task,
        dag=dag,
    )

    t3 = PythonOperator(
        task_id='train_model',
        python_callable=train_task,
        dag=dag,
    )

    t1 >> t2 >> t3
    
except ImportError:
    pass
