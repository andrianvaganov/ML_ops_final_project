# Model registry

File-based registry моделей.

Структура runtime-файлов:

- `models/<version>/model.joblib`
- `models/<version>/metadata.json`
- `models/<version>/metrics.json`
- `index.json`
- `production.json`

`production.json` хранит указатель на версию, которую читает API.
Runtime-артефакты не добавляются в git.
