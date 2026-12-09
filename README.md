# Avito ML CUP 2026

Решение задачи персонализированного ранжирования объявлений: для каждой ленты нужно упорядочить заданный набор кандидатов по вероятности положительного действия пользователя.

**Лучший подтверждённый public NDCG: 0.3698845364.** Финальный ансамбль: 90% `v7 feed gate` и 10% CatBoost, обученного на 262 144 лентах. Перед смешиванием оценки стандартизуются внутри каждой ленты. Параметры сохранены в [configs/best_ensemble.json](configs/best_ensemble.json), сравнения — в [docs/RESULTS.md](docs/RESULTS.md).

[Соревнование](https://ods.ai/competitions/avitotechrecsys2026) · [Данные организаторов](https://ods.ai/competitions/avitotechrecsys2026/dataset)

## Что внутри

- CatBoost с историей действий, семантическими сходствами, статистиками объявлений и категорий, itemKNN и относительными признаками внутри ленты.
- Нейросетевые и статистические компоненты полного v6, верхний стек и зависящее от ленты смешивание v7.
- Подготовка данных, локальная оценка, проверка формата submission и тесты на синтетических данных.

Данные соревнования, обученные модели, предсказания и рабочие кэши не включены. Неудачные отдельные эксперименты и локальные журналы также исключены. Исходные имена модулей сохранены: скрипты поздних этапов проверяют контрольные суммы кода и промежуточных результатов.

## Установка

Использовался Python 3.12. Команды ниже рассчитаны на запуск из корня репозитория.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

Для запуска моделей достаточно `requirements.txt`. На Linux без GPU можно предварительно установить соответствующую CPU-сборку PyTorch из официального индекса. Фиксированные версии отражают рабочее окружение; перенос полного обучения между платформами отдельно не проверялся.

## Запуск базового CatBoost

Скачайте `competition.zip` и `sample_submission.parquet` у организаторов и положите в корень проекта. Архив читается напрямую; самостоятельно распаковывать его не нужно. Подготовка признаков использует дисковый кэш и требует свободного места помимо самого архива.

Это самостоятельный стартовый вариант на 8 192 лентах. Он позволяет проверить подготовку данных, обучение и создание ответа; результат лучшего ансамбля относится к другому, многоэтапному запуску.

```bash
python avito_rank.py prepare dev --features context --output .avito_cache/dev.parquet
python avito_rank.py prepare train --features context --feeds 8192 --compact --output .avito_cache/train8192.parquet
python avito_rank.py train --train .avito_cache/train8192.parquet --dev .avito_cache/dev.parquet --features context --loss QuerySoftMax --one-hot-max-size 64 --iterations 175 --patience 32 --depth 6 --rate 0.16 --threads 6 --output runs/baseline
python avito_rank.py prepare test --features context --output .avito_cache/test.parquet
python avito_rank.py predict --model runs/baseline/model.cbm --input .avito_cache/test.parquet --output submission_baseline.parquet
python avito_eval.py submission_baseline.parquet --template sample_submission.parquet
```

## Основные модули

| Файл | Назначение |
| --- | --- |
| `avito_data.py`, `avito_features.py` | Чтение архива, история пользователя и признаки кандидатов |
| `avito_rank.py` | Самостоятельная подготовка, обучение и инференс CatBoost |
| `avito_eval.py` | Полная NDCG по лентам, bootstrap по пользователям, проверка submission |
| `avito_train_selected.py`, `avito_item_knn.py` | Выборка целых лент, временные статистики и itemKNN |
| `avito_catboost_current.py`, `avito_large_train.py` | Принятый рецепт на 66 признаках и масштабирование до 262 144 лент |
| `avito_v4_*`, `avito_v5_*`, `avito_v6_*` | Компоненты и подготовительные этапы полного стека |
| `avito_v7_*` | Дополнительные сигналы и зависящий от ленты gate |
| `avito_gate_catboost.py`, `avito_gate_catboost_submit.py` | Проверка вклада нового CatBoost и сборка финального ансамбля |

Для восстановления полного запуска нужны промежуточные артефакты, отсутствующие в Git. Порядок этапов и ограничения воспроизводимости описаны в [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Оценка

Основная метрика — средняя **полная NDCG по лентам**, с одинаковым весом каждой ленты. Оценки приводятся к Float32; совпавшие оценки разрешаются пессимистично для положительных действий. Проверяются ранний и поздний временные блоки, а для верхнего стека — пользовательские out-of-fold и forward-сравнения. Историческая валидация использовалась многократно, поэтому небольшие локальные приросты не считаются доказательством роста на public.

Формат ответа: Parquet с `feed_id: Int32`, `item_id: Int32`, `score: Float32` и точным набором пар из шаблона. Скрипты только создают локальный файл; загрузка на платформу выполняется отдельно.
