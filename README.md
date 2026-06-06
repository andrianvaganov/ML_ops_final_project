# Warehouse Stock ML System

Итоговый проект "Развертывание ML-моделей".

Тема: расчет складских запасов сетевого магазина. Система прогнозирует спрос по паре товар-магазин и считает рекомендуемый запас. Цель - снизить число out-of-stock ситуаций без лишнего увеличения остатков.

## Состав

- ML-манифест, уровень зрелости 2
- архитектура ML-системы
- sklearn Pipeline для модели.
- training job для обучения и сохранения артефактов
- Airflow DAG для переобучения
- API для инференса и проверки состояния.
- file-based model registry
- IaC, CI/CD и мониторинг
- MDD-анализ latency, ADR

## Структура

```text
docs/
  adr/
  architecture.md
  deployment.md
  mdd_latency_analysis.md
  ml_manifest.md
  sli_slo.md
dags/
  warehouse_stock_retraining_dag.py
infra/
  terraform/
  cloud-init/
monitoring/
  prometheus.yml
  alerts.yml
src/warehouse_ml/
  api.py
  data.py
  features.py
  pipeline.py
  retraining.py
  serving.py
  training.py
scripts/
  run_mdd_analysis.py
  run_training.py
artifacts/
  README.md
registry/
  README.md
  production.json
  models/<version>/
reports/
  latency_distribution.svg
  mdd_latency_summary.json
```

## Запуск расчетов

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_training.py
python3 scripts/run_mdd_analysis.py
```

Файлы модели:

- `model.joblib` - sklearn Pipeline;
- `model.json` - metadata модели
- `metrics.json` - MAE, RMSE, MAPE и бизнес-прокси
- `validation_predictions.csv` - прогнозы на валидационной выборке.

Registry:

- `registry/models/<version>/model.joblib` - сохраненная версия модели
- `registry/models/<version>/metadata.json` - metadata версии;
- `registry/models/<version>/metrics.json` - метрики версии
- `registry/production.json` - production-указатель для API.

Файлы MDD:

- `docs/mdd_latency_analysis.md` - анализ latency;
- `docs/adr/0001-adopt-improved-serving-path-for-latency.md` - ADR
- `reports/mdd_latency_summary.json` - статистика теста
- `reports/latency_distribution.svg` - график распределений latency, построен через matplotlib.

## API

```bash
PYTHONPATH=src uvicorn warehouse_ml.api:app --host 0.0.0.0 --port 8000
```

Endpoint'ы:

- `GET /health` - состояние сервиса и артефактов модели;
- `POST /predict` - прогноз дневного спроса
- `POST /recommend-stock` - прогноз спроса, рекомендуемый запас и объем дозакупки;
- `GET /metrics` - HTTP-метрики FastAPI и модельные gauges в формате Prometheus.

Пример запроса:

```bash
curl -X POST http://localhost:8000/recommend-stock \
  -H "Content-Type: application/json" \
  -d '{"date":"2026-06-01","store_id":1,"product_id":1,"promo":0,"inventory_on_hand":25}'
```

## Docker Compose

```bash
docker compose up -d --build api
curl http://localhost:8000/health
```

С мониторингом:

```bash
docker compose --profile monitoring up -d --build
```

Остановка:

```bash
docker compose --profile monitoring down --remove-orphans
```

## Airflow DAG

DAG: `dags/warehouse_stock_retraining_dag.py`.

1. Читает сигналы переобучения.
2. Выбирает ветку `train` или `skip`
3. Запускает обучение.
4. Проверяет качество модели
5. Регистрирует кандидата в registry.
6. Переключает production-артефакт на новую модель.

Переменные окружения:

- `WAREHOUSE_RECEIPTS_SINCE_TRAINING` - число чеков после последнего обучения;
- `WAREHOUSE_S3_DATA_READY` - данные загружены в S3/object storage
- `WAREHOUSE_MODEL_ACCURACY_PROXY` - прокси качества модели, порог деградации `< 0.85`;
- `WAREHOUSE_MODEL_EXPIRES_AT` - ISO-время истечения модели, например `2026-06-01T12:00:00Z`

## Архитектура

Выбрана гибридная архитектура:

- обучение и пересчет рекомендаций выполняются batch job;
- сервис инференса отдает прогноз и рекомендацию через API
- переобучение запускается оркестратором при появлении новых данных, деградации качества или истечении срока действия модели.
