# Energy Consumption Forecasting

This project forecasts household power consumption using XGBoost. It includes a training pipeline, an inference API, and a monitoring system. All project parameters and configurations are defined in `configs/configs.py`.

## Getting Started

First, unzip the dataset:
```bash
gzip -dk data/household_power_consumption.txt.gz
```

Start the Docker network:
```bash
docker-compose -f infra/docker/docker-compose.yml up -d --build
```

## Running Tests

Run unit tests inside the inference container to verify the code:
```bash
docker exec docker-inference-1 pytest --cov=src tests/
```
All tests should pass, and the code coverage should be **above 80%**.

## Training the Model

The `models/` folder starts empty. To train the model, we use an Airflow pipeline. The DAG is scheduled to run daily at **23:59**.

1. Go to the Airflow DAG: http://localhost:8080/dags/energy-training
2. Trigger the DAG manually.

The pipeline includes a comprehensive **model validation** step. It runs multiple robustness checks, one of which compares the model against a baseline (Linear Regression). Expected results are in `reference_models/`.

## Inference API

Once trained, check if the API is working:
```bash
curl http://localhost:8000/health
```
Response: `{"status":"ok","model_loaded":true}`

## Monitoring & Alerts

Prometheus alerts are available here: http://localhost:9093/alerts

To verify integration, we can trigger three specific alerts:

1. **High Error Rate**:
   Run the trigger script to send invalid requests:
   ```bash
   python tests/integration/trigger_error_alert.py
   ```

2. **High Latency**:
   - Lower the latency threshold in `infra/telemetry/alerts.yml` (e.g., to `0.0001`).
   - Restart Prometheus:
     ```bash
     docker restart docker-prometheus-1
     ```
   - Run the latency trigger script:
     ```bash
     python tests/integration/trigger_latency_alert.py
     ```

3. **Service Down**:
   Stop the inference container:
   ```bash
   docker stop docker-inference-1
   ```

Note: Alerts may take some time (up to a few minutes) to appear.

## Grafana Dashboard

View the service at: http://localhost:3000/dashboards

A screenshot of the final dashboard is available as `dashboard.png` in the root of this repository.

## Stopping the Services

To stop the network:
```bash
docker-compose -f infra/docker/docker-compose.yml down
```
