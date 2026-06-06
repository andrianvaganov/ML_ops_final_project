# Training artifacts

Каталог для артефактов обучения.

Генерируемые файлы:

- `model.joblib` - sklearn Pipeline;
- `model.json` - metadata модели
- `metrics.json` - метрики качества
- `validation_predictions.csv` - прогнозы на валидационной выборке

Создание файлов:

```bash
python3 scripts/run_training.py
```
