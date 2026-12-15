# Проверка исправленной версии

Дата повторной проверки: 15 декабря 2026 года. Linux, Python 3.12.16, CPU.

## Результаты

| Проверка | Результат |
|---|---|
| pytest | 88 passed, 0 failed |
| Покрытие src/mlops_my | 91.84%, порог 90% |
| Ruff / форматирование / ty / uv.lock | Passed |
| MLflow portability | Обе модели загружены и выполнили предсказание в новом venv без исходного checkout |
| Зависимости моделей | Установлены из сохранённых requirements, включая официальный CPU torch |
| DVC | Кеш, три конфигурации, exp apply, идемпотентная публикация |
| Пустой MLflow backend | Три обучения восстановлены из полного кеша без обучения; Registry прошёл |
| Повреждённые данные | Изменения признаков, меток и scaler отвергаются до обучения/оценки |
| Registry failures | Ошибки до переключения и после принятого сервером запроса не оставляют новый champion |
| Atomic publication | Сбои копирования/установки каталога/смены указателя сохраняют старую согласованную пару |
| DVC cleanup | Удаление кешируемой сборки не удаляет опубликованную версию API |
| HTTP / serve | Настоящие запросы и инференс без torch/mlflow/sklearn/matplotlib/onnx |
| Airflow 2.11.0 | Все 10 задач success в настоящем локальном dags test |
| Compose config | Основной, dev и Airflow прошли config --quiet |
| Kubernetes schema | kubeconform strict: 12 valid, 0 invalid |

## Исправления

| Проблема | Исправление |
|---|---|
| DVC cache restored no MLflow runs | pure training plus idempotent always-changed publication stage |
| CPU torch missing from model dependency index | official CPU index, platform markers and explicit versions |
| Lightning model depended on source checkout | embedded code_paths and explicit Lightning runtime dependencies |
| modified NPZ accepted with stale metadata | prepared_sha256 validated before training/publication/export/evaluation |
| champion changed before validation | verify candidates first; rollback alias and local files after commit failure |
| publication could mix model and metadata | immutable releases and atomic current.json; serving independent of DVC build cache |

## Метрики модели

| Запуск | Validation accuracy | Loss | Выбранная эпоха |
|---|---:|---:|---:|
| short | 85.00% | 0.498634 | 4 |
| baseline | 100.00% | 0.024624 | 9 |
| fast | 99.50% | 0.010148 | 32 |

Выбран baseline. Test: 397/400 = 99.25%, loss 0.019238. Максимальная ошибка ONNX/PyTorch менее 3.82e-6; классы совпали.

## Точный объём восстановления

Активная модель проверена с настоящими DVC push/pull. Проверка трёх кешированных экспериментов без повторного обучения выполнялась после переноса полного локального DVC cache в новый клон с пустым MLflow. Три новых run созданы, повторная публикация использует существующий run. Только наличие записей run-cache без соответствующих выходных объектов не гарантирует cache hit: в таком случае DVC вправе пересчитать стадию.

## Границы проверки

Docker daemon недоступен. Полные сборки и запуск Compose/PostgreSQL/Airflow в контейнерах, а также kind не выполнялись. Подготовлены реальные проверки и CI jobs, но наличие файлов не заменяет выполнение. Airflow DAG проверен локально с SQLite; контейнерный LocalExecutor/PostgreSQL отдельно не подтверждён. GitHub не обновлялся.

## Версии

| Пакет | Версия |
|---|---|
| torch | 2.15.0+cpu |
| numpy | 2.5.5 |
| mlflow | 3.18.1 |
| dvc | 3.67.1 |
| onnx | 1.23.2 |
| onnxruntime | 1.32.0 |
| fastapi | 0.168.0 |
| pytorch-lightning | 2.6.6 |
| pytest | 9.2.0 |
| ruff | 0.17.1 |
| ty | 0.0.89 |

## Повторный аудит: четыре дополнительных исправления

Все A1–A4 исправлены; описание и названия регрессионных тестов находятся в `second_audit_fixes.md`.

Полный `scripts/verify.py`: 88 passed, 0 failed, покрытие 91.84%. DVC пересобрал изменившийся экспорт и проверил ранее опубликованную модель без обучения. Настоящий MLflow HTTP server и изолированный serve runtime/HTTP проверены повторно. Полный demo выполнен в новой копии исходников без Git с параметрами по умолчанию; test accuracy 99.25%, объектов 400.

Проверки переноса полного DVC cache/remote, установки requirements моделей в чистый venv, локального Airflow dags test и статические проверки Compose/Kubernetes в таблице выше относятся к предыдущему проходу 14 декабря и в данном проходе повторно не выполнялись. Контейнерные сборки и запуск инфраструктуры по-прежнему не выполнялись: Docker недоступен.
