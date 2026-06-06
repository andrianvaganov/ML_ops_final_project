# ADR-0001: improved serving path для latency

## Status

Accepted

## Context

Система расчета запасов отдает прогноз спроса и рекомендацию по запасу через API. Для внутренних потребителей важна задержка ответа, так как endpoint может вызываться из интерфейсов планирования и внутренних сервисов.

В MDD-анализе сравниваются два набора latency:

- existing system: `N(3.5, 0.4)`, `n = 500000`;
- improved system: `N(2.0, 0.4)`, `n = 500000`

Архитектурный вопрос: нужно ли принимать improved serving path.

Под improved serving path понимается:

- загрузка модели вне request path;
- FastAPI как тонкий слой инференса
- `/health` для health-check;
- `/metrics` через `prometheus-fastapi-instrumentator`
- обучение остается в Airflow, а не в API.

## Decision

Гипотезы:

- `H0`: improved system не снижает mean latency относительно existing system.
- `H1`: improved system снижает mean latency относительно existing system

Тест:

- Welch t-test для двух независимых выборок.

Уровень значимости:

- `alpha = 0.05`.

Результаты:

- existing mean latency: `3.4995` seconds;
- improved mean latency: `1.9992` seconds
- mean difference `improved - existing`: `-1.5003` seconds;
- 95% confidence interval: `[-1.5019, -1.4988]` seconds;
- relative latency reduction: `42.87%`
- t-statistic: `-1875.0793`;
- p-value: `< 1e-300`.

Решение:

`H0` отклоняется. Принимается improved serving path: FastAPI-сервис с отдельным обучающим контуром, health-check и Prometheus-метриками.

## Consequences

Положительные последствия:

- latency API ниже;
- `/health` используется в CI/CD и проверках контейнера
- `/metrics` дает входную точку для Prometheus;
- обучение отделено от serving.

Ограничения:

- появляется несколько зон ответственности: serving, retraining, monitoring, deployment;
- API-контейнеру нужен доступный production-артефакт модели
- пороги мониторинга придется поддерживать вместе с модельными метриками.

## Validation

Расчет:

```bash
python3 scripts/run_mdd_analysis.py
```

Файлы:

- `docs/mdd_latency_analysis.md`;
- `reports/mdd_latency_summary.json`
- `reports/latency_distribution.svg`.
