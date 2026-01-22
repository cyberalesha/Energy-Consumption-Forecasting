from airflow import DAG
from docker.types import Mount
from airflow.providers.docker.operators.docker import DockerOperator
from airflow.operators.bash import BashOperator
from datetime import timedelta, datetime
from configs.configs import PathsConfig

default_args = {
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

dag = DAG(
    "energy-training",
    default_args=default_args,
    schedule="59 23 * * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
)

docker_kwargs = {
    "image": "energy-forecast:latest",
    "docker_url": "unix://var/run/docker.sock",
    "network_mode": "bridge",
    "auto_remove": "success",
    "mounts": [
        Mount(source=PathsConfig.host_data_dir, target="/app/data", type="bind"),
        Mount(source=PathsConfig.host_models_dir, target="/app/models", type="bind"),
    ],
    "mount_tmp_dir": False,
    "shm_size": "2147483648", # 2GB 
}

preprocessing_task = DockerOperator(
    task_id="preprocessing",
    command="python src/training.py --preprocess",
    dag=dag,
    **docker_kwargs
)

features_task = DockerOperator(
    task_id="features",
    command="python src/training.py --features",
    dag=dag,
    **docker_kwargs
)

training_task = DockerOperator(
    task_id="training",
    command="python src/training.py --training",
    dag=dag,
    **docker_kwargs
)

validation_task = DockerOperator(
    task_id="validation",
    command="python src/validate_model.py",
    dag=dag,
    **docker_kwargs
)

reload_task = BashOperator(
    task_id="reload_model",
    bash_command="curl -X POST http://inference:8000/reload",
    dag=dag,
)

(
    preprocessing_task
    >> features_task
    >> training_task
    >> validation_task
    >> reload_task
)
