# IaC и CI/CD

## Docker Compose

API-сервис описан в `docker-compose.yml`.

```bash
docker compose up -d --build api
docker compose ps
curl http://localhost:8000/health
```

Мониторинг:

```bash
docker compose --profile monitoring up -d --build
```

Компоненты:

- `api` - FastAPI-сервис с `/health`, `/predict`, `/recommend-stock`, `/metrics`;
- `prometheus` - сбор метрик API
- `grafana` - визуализация метрик.

Остановка:

```bash
docker compose --profile monitoring down --remove-orphans
```

## Облачная инфраструктура

Terraform-конфигурация находится в `infra/terraform`.

Создаются:

- VPC network;
- subnet
- security group с доступом к SSH и API;
- VM для API-сервиса
- cloud-init сценарий: установка Docker, клонирование репозитория, запуск `docker compose up -d --build api`.

Запуск:

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
terraform init
terraform plan
terraform apply -auto-approve
terraform output health_url
```

Удаление инфраструктуры:

```bash
terraform destroy -auto-approve
```

## CI/CD

Workflow `.github/workflows/ci-cd.yml` выполняет:

1. Установку Python-зависимостей.
2. Запуск обучающего пайплайна
3. Запуск MDD-анализа.
4. Проверку serving-логики
5. Проверку retraining-сигналов.
6. Сборку Docker image API
7. Проверку `docker compose config`.
8. Публикацию image в GHCR при push в `main`
9. Deploy на VM по SSH при наличии secrets.
10. Decommission через `workflow_dispatch`

Secrets для deploy:

- `DEPLOY_HOST`;
- `DEPLOY_USER`
- `DEPLOY_SSH_KEY`.

Terraform-decommission через CI требует настроенного состояния Terraform и переменных облака. Базовый командный путь: `terraform destroy`.
