# MLops_my: полный учебный MLOps-проект

Автор: **Арсений Воронов — sunlite63**.

Учебный проект синтетической бинарной классификации с полным циклом работы модели:
подготовкой данных, обучением MLP, отслеживанием экспериментов, регистрацией,
экспортом в ONNX и HTTP-инференсом. DVC управляет этапами и кешем, MLflow —
экспериментами и версиями моделей, Docker и Kubernetes — запуском сервисов,
Airflow — оркестрацией процесса. Результаты и границы проверки приведены в разделе 15.

## 1. Что делает модель

Один объект содержит 8 чисел. Признаки генерируются из стандартного нормального распределения.
Метка равна 1, если сумма признаков положительна, иначе 0:

```python
label = int(sum(features) > 0)
```

Это учебная задача с известным правилом. Полученная accuracy не является результатом
на реальных медицинских, химических или финансовых данных.

По умолчанию создаются **2000 объектов**: **1200 train, 400 validation, 400 test**.
Разбиение стратифицированное и фиксируется seed. Стандартизация вычисляется только по train.
Архитектура: `8 → Linear(32) → ReLU → Dropout(0.1) → Linear(2)`.
Обучение: Adam и CrossEntropyLoss по логитам.

Лучшая эпоха выбирается по максимальной validation accuracy, при равенстве — по меньшему
validation loss. Веса этой эпохи восстанавливаются перед сохранением. Файл `splits.npz` защищён SHA-256:
подмена train/validation/test, меток или scaler отклоняется до использования данных. По тому же правилу
Registry сравнивает запуски. Demo и Airflow ограничивают сравнение ID текущих трёх запусков. Test используется отдельной командой после выбора модели.

## 2. Инструменты и их роль

| Инструмент | Для чего используется | Где находится |
|---|---|---|
| Git | История кода и основа DVC Experiments | Репозиторий; `scripts/init_git.py` для ZIP |
| uv | Окружение и точные версии зависимостей | `pyproject.toml`, `uv.lock` |
| PyTorch | Датасет, MLP, обучение, сохранение весов | `src/mlops_my/` |
| scikit-learn | Стратифицированное разбиение | `data.py` |
| DVC | Данные, зависимости этапов, кеш и эксперименты | `.dvc/`, `dvc.yaml`, `dvc.lock` |
| MLflow | Параметры, история метрик, графики, модели | `train.py`, `tracking.py` |
| MLflow Model Registry | Версии, alias champion/challenger | `registry.py` |
| PyTorch Profiler | Время инференса, аллокации и Chrome Trace | `profile.py` |
| ONNX / ONNX Runtime | Экспорт и инференс без PyTorch | `export.py`, `runtime.py` |
| FastAPI / Uvicorn | HTTP API | `api.py` |
| Docker / BuildKit | Раздельные образы обучения и инференса | Два Dockerfile |
| Docker Compose | MLflow → обучение → API | `compose.yaml`, `compose.dev.yaml` |
| kind / Kubernetes | Реплики, Service, rollout и rollback | `k8s/`, `scripts/kind_demo.py` |
| ConfigMap / Secret / PV / PVC | Настройки, API-ключ, постоянная модель | `k8s/config*.yaml` |
| ResourceQuota / LimitRange | Ограничения ресурсов | `k8s/config.yaml` |
| pytest / Hypothesis / pytest-cov | Unit, property, metamorphic, smoke, overfit и e2e | `tests/` |
| Ruff / ty | Линтинг, форматирование, типы | `pyproject.toml` |
| PyTorch Lightning | Альтернативный сценарий с MLflow autolog | `train_autolog.py` |
| GitHub Actions | Автоматическая проверка после push/PR | `.github/workflows/checks.yaml` |
| Apache Airflow + PostgreSQL | Бонус: оркестрация полного ML-процесса | `airflow/`, `compose.airflow.yaml` |

Airflow запускает те же команды, что доступны вручную. DVC хранит зависимости и версии
результатов; MLflow хранит эксперименты; Airflow задаёт порядок выполнения и повторы задач.

## 3. Требования

- Python **3.12**; проект ограничен этой minor-версией.
- Git и [uv](https://docs.astral.sh/uv/getting-started/installation/).
- Интернет при первой установке зависимостей и загрузке Docker-образов.
- Для контейнерных разделов: запущенный Docker Desktop в режиме **Linux containers**
  и Docker Compose v2.
- Для Kubernetes: `kind` и `kubectl` в PATH.
- Для Airflow желательно выделить Docker около **8 ГБ RAM**.

Обучение выполняется на CPU. CUDA и видеокарта не требуются. Пакет PyTorch в uv берётся
из официального CPU-индекса. Airflow устанавливается отдельно от основного окружения:
для обычной работы не нужно выполнять `pip install apache-airflow` в `.venv`.

Все команды ниже выполняются из корня проекта. Блоки PowerShell рассчитаны на Windows.
Для Git/DVC удобен короткий путь без кириллицы, например `D:\MLops\MLops_my`.

### Windows: временные файлы и пути

Рабочая конфигурация: Windows 10 22H2, сборка 19045.6456, Python 3.12.16,
WSL 2 и Docker Desktop с Linux-контейнерами. Проект размещён в `D:\MLops\MLops_my`,
кеш uv — в `D:\MLops\cache\uv`, Python — в `D:\MLops\tools\python`,
диск Docker — в `D:\MLops\Docker`. Установка Airflow в Windows-окружение Python
не требуется: он запускается в Linux-контейнерах.

В начале каждой новой сессии PowerShell перед проверками выполнить:

```powershell
cd D:\MLops\MLops_my
New-Item -ItemType Directory -Path "D:\MLops\tmp" -Force | Out-Null
$env:TEMP = "D:\MLops\tmp"
$env:TMP = "D:\MLops\tmp"
$env:PYTEST_ADDOPTS = "--basetemp=D:/MLops/tmp/pytest-full"
```

Эти настройки действуют в текущем PowerShell и его дочерних процессах.
Каталог `pytest-full` предназначен только для временных файлов тестов: pytest может
очищать его. Не хранить в нём свои данные. Прямые слеши в `PYTEST_ADDOPTS` нужны
для корректного разбора аргументов.

При стандартном временном пути с кириллицей наблюдалась ошибка загрузки MLflow-модели:
`RuntimeError: We ran into an error when deserializing the saved file`.
Вложенная ошибка `PyTorchFileReader` указывала на файл в профиле Windows с кириллицей.
После переноса временных файлов в указанный каталог отдельный тест и полный прогон
завершились успешно. Порог покрытия остаётся 90%.

Если PowerShell перестал выводить сообщения после выделения текста мышью,
снять выделение клавишей Enter или Esc: выделение может приостанавливать консоль.

## 4. Быстрый запуск: обучение, Registry, ONNX и API

Распаковать проект в отдельный каталог и открыть PowerShell:

```powershell
cd D:\MLops\MLops_my
uv sync --locked
uv run --locked python -m mlops_my.demo
```

Команда автоматически:

1. Создаёт CSV и фиксированные train/validation/test.
2. Обучает `short`, `baseline`, `fast` и записывает их в MLflow.
3. Сравнивает запуски по validation и регистрирует две лучшие модели.
4. Назначает `champion`, скачивает именно его checkpoint и проверяет его предсказания.
5. Экспортирует champion в ONNX вместе со стандартизацией.
6. Сравнивает логиты и классы PyTorch/ONNX на батчах 1, 4 и 400.
7. Профилирует CPU-инференс и оценивает выбранную модель на test.
8. Проверяет HTTP-маршруты через FastAPI TestClient.

Для этой команды не нужны запущенные Docker, MLflow server или Airflow.
MLflow по умолчанию использует SQLite в `artifacts/mlflow/`.

Основные результаты:

| Путь | Содержимое |
|---|---|
| `artifacts/demo-data/` | CSV, разбиения и параметры стандартизации |
| `artifacts/experiments/` | Веса, метрики, история и график каждого запуска |
| `artifacts/registry/selection.json` | Ранжирование запусков и выбранная версия |
| `artifacts/registry/champion.pt` | Checkpoint выбранной модели |
| `artifacts/export/current.json` | Атомарный указатель активной версии |
| `artifacts/export/releases/<version>/model.onnx` | Неизменяемая модель для инференса |
| `artifacts/export/releases/<version>/model.json` | Хеш, версия, training_id/run_id и проверка экспорта |
| `artifacts/evaluation.json` | Итоговая test-оценка |
| `artifacts/profile/trace.json` | Трасса профилирования |
| `artifacts/demo-report.json` | Общий отчёт |

Для настоящего HTTP-сервера:

```powershell
uv run --locked uvicorn mlops_my.api:app --host 127.0.0.1 --port 8000
```

Оставить терминал работающим. В другом PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{features = @(1,1,1,1,1,1,1,1)} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

Ожидаемый класс для восьми единиц — 1, для восьми минус единиц — 0.
`/predict` возвращает `class_id` и вероятности двух классов; `/health` — состояние,
версию модели, SHA-256 и метку развёртывания. Документация API: <http://127.0.0.1:8000/docs>.
Остановка сервера: `Ctrl+C`.

Отдельная автоматическая проверка настоящего HTTP-сервера:

```powershell
uv run --locked python scripts/smoke_api.py
```

Она сама выбирает свободный локальный порт, запускает Uvicorn, проверяет предсказания,
HTTP 401 без ключа и HTTP 422 при неверном числе признаков, затем останавливает сервер.

## 5. Структура кода

| Модуль | Ответственность |
|---|---|
| `config.py` | Чтение и проверка `params.yaml` |
| `data.py` | Генерация CSV, стратификация, scaler и DataLoader |
| `model.py` | DenseBlock, SimpleClassifier, Predictor и checkpoint |
| `trainer.py` | Adam, обучение, validation, восстановление лучшей эпохи |
| `train.py` | Обучение; `--no-track` сохраняет только локальные результаты |
| `publication.py` | Идемпотентная публикация готовых результатов в MLflow |
| `integrity.py` | Проверка хеша NPZ и соответствия метаданных |
| `bundle.py` | Неизменяемые версии и атомарное переключение модели |
| `tracking.py` | Tracking URI и поиск сопоставимых запусков |
| `registry.py` | Регистрация версий, champion/challenger, получение checkpoint |
| `export.py` | ONNX с предобработкой и проверкой совпадения |
| `runtime.py` | Лёгкий ONNX-инференс и проверка SHA-256 |
| `api.py` | HTTP API и необязательный API-ключ |
| `evaluate.py` | Независимая test-оценка |
| `profile.py` | CPU-профилирование |
| `train_autolog.py` | Альтернатива через Lightning и MLflow autolog |
| `container_train.py` | Публикация модели в Docker volume |
| `demo.py` | Полный локальный пример одной командой |

Пакет теперь называется `mlops_my` и находится в `src/mlops_my`.
Старый каталог `scr` удалён. Корневой `main.py` запускает тот же полный пример, что и
`python -m mlops_my.demo`. Функция `calculate_sum` сохранена в пакете.

## 6. Пошаговое обучение и MLflow

```powershell
uv run --locked python -m mlops_my.data generate
uv run --locked python -m mlops_my.data prepare
uv run --locked python -m mlops_my.train --name short --epochs 4 --learning-rate 0.001 --hidden-size 8 --output artifacts/manual/short
uv run --locked python -m mlops_my.train --name baseline --output artifacts/manual/baseline
uv run --locked python -m mlops_my.train --name fast --epochs 35 --learning-rate 0.02 --output artifacts/manual/fast
```

Здесь используется `data/prepared/`. Быстрый demo хранит своё разбиение отдельно в
`artifacts/demo-data/prepared/`, чтобы его входные данные не перезаписывали DVC-данные.

MLflow сохраняет гиперпараметры, метрики по эпохам, лучшую validation-метрику, график,
checkpoint, модель с предобработкой, хеш CSV, хеш разбиения и SHA Git-коммита.
В ZIP без Git SHA обозначается как `unversioned`; обучение от этого не ломается.

Для просмотра локальных запусков:

```powershell
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow/tracking.db --artifacts-destination artifacts/mlflow/store
```

Открыть <http://127.0.0.1:5000>, выбрать `synthetic-classifier`, отметить запуски и нажать Compare.
В этом случае ранее созданные локальные артефакты остаются на том же компьютере.

Если нужен именно HTTP tracking с новым отдельным хранилищем:

```powershell
New-Item -ItemType Directory -Force artifacts/mlflow-server | Out-Null
uv run --locked mlflow server --host 127.0.0.1 --port 5000 --workers 1 --backend-store-uri sqlite:///artifacts/mlflow-server/tracking.db --artifacts-destination artifacts/mlflow-server/store
```

В другом терминале:

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
uv run --locked python -m mlops_my.train --name http-baseline
```

Все команды Registry и обучения должны использовать тот же tracking URI.
Для возвращения к встроенному локальному хранилищу удалить эту переменную из текущего терминала:

```powershell
Remove-Item Env:MLFLOW_TRACKING_URI -ErrorAction SilentlyContinue
```

## 7. DVC: данные, кеш и эксперименты

Для распакованного ZIP один раз создать локальную Git-историю:

```powershell
uv run --locked python scripts/init_git.py
```

Скрипт не обращается к GitHub. Если история уже существует, он не меняет коммиты.
В новом каталоге начальный коммит создаётся от технического автора `MLOps local setup`.

Пайплайн:

| Этап | Результат |
|---|---|
| `generate` | `data/raw/synthetic.csv` |
| `prepare` | `data/prepared/` |
| `train` | `artifacts/train/`, лучшая validation-эпоха |
| `profile` | Трасса и измерения CPU |
| `export` | Сборка ONNX в кешируемом `artifacts/dvc-export/` |
| `track` | Проверка MLflow и публикация готовой версии в `artifacts/export/` |

```powershell
uv run --locked dvc repro
uv run --locked dvc dag
uv run --locked dvc status
uv run --locked dvc repro
```

Если входы и параметры не менялись, повторный запуск пропускает вычислительные стадии.
Стадия `track` выполняется каждый раз: проверяет текущий MLflow, загружает сохранённую модель
и checkpoint и повторно использует исправную публикацию. Если файлы отсутствуют или повреждены,
создаёт новый run из кешированных результатов без повторного обучения. Непригодный run получает
`publication_valid=false` и исключается из сравнения Registry. Для исправной публикации дубликаты
не создаются.
Поэтому `dvc status` может показывать `track: always changed` — это ожидаемое поведение.
Изменение только `train.learning_rate` не требует новой генерации CSV.
Изменение `dataset.split_seed` меняет разбиение и последующие стадии.

Три DVC-эксперимента:

```powershell
uv run --locked dvc exp run -n short -S train.epochs=4 -S train.learning_rate=0.001 -S train.hidden_size=8
uv run --locked dvc exp run -n baseline -S train.epochs=25 -S train.learning_rate=0.01 -S train.hidden_size=32
uv run --locked dvc exp run -n fast -S train.epochs=35 -S train.learning_rate=0.02 -S train.hidden_size=32
uv run --locked dvc exp show --no-pager
uv run --locked dvc exp apply baseline
uv run --locked dvc params diff
uv run --locked dvc metrics diff
```

При повторном использовании уже существующего имени выбрать новое имя, например `baseline-2`.
В приведённой ниже проверке лучшую validation accuracy получил `baseline`.
В другом окружении выбирать эксперимент следует по фактическим validation-метрикам.
Test не входит в DVC-пайплайн и не используется для перебора параметров.

Локальный remote для обмена данными и моделями:

```powershell
New-Item -ItemType Directory -Force ../mlops-my-dvc-remote | Out-Null
uv run --locked dvc remote add --local --default local-store ../mlops-my-dvc-remote
uv run --locked dvc push
```

В другом клоне с тем же доступным каталогом remote настроить такой же путь и выполнить `dvc pull`.
Для переноса кеша запусков использовать `dvc push --run-cache` / `dvc pull --run-cache`.
Само наличие записей run-cache не гарантирует, что все альтернативные выходные файлы уже
загружены локально: для экспериментов нужны также их Git/DVC refs и соответствующие объекты кеша.
Если нужных объектов нет, DVC корректно пересчитает стадию. Проверка публикации без обучения
выполнялась после переноса полного локального кеша трёх экспериментов в новый клон.
`.dvc/config.local` и содержимое кеша не попадают в Git. Генератор позволяет восстановить
данные без доступа к remote. `dvc.lock` фиксирует хеши входов, выходов и параметры стадий.
JSON-метрики также кешируются DVC: `exp apply` восстанавливает их вместе с весами.
После `dvc pull` или `dvc exp apply` выполнить `dvc repro`: стадия `track` опубликует восстановленное
обучение в выбранном MLflow. Локальный `training_id` сохраняется, а `run_id` относится к конкретному
backend. Для Registry по-прежнему нужны минимум два обучения: можно восстановить/запустить
два DVC-эксперимента; их результаты автоматически попадут в MLflow без повторного обучения.

Demo и DVC используют общий активный каталог `artifacts/export/`. При переключении сценария
модель в нём может замениться. DVC кеширует сборку отдельно в `artifacts/dvc-export/`;
стадия `track` копирует целую версию в каталог обслуживания и атомарно переключает указатель.
Очистка каталога сборки DVC не удаляет уже опубликованную версию.
Для параллельного хранения моделей использовать отдельный `--output`.

## 8. Registry: экспортируется именно выбранная модель

После минимум двух запусков на одних данных:

```powershell
uv run --locked python -m mlops_my.registry
uv run --locked python -m mlops_my.export --checkpoint artifacts/registry/champion.pt --output artifacts/selected-export --version selected
uv run --locked python -m mlops_my.evaluate --model artifacts/selected-export/current.json
```

Registry отбрасывает запуски с другими хешами CSV, разбиения или подготовленного NPZ. Две лучшие модели получают
версии; лучшая — alias `champion`, следующая — `challenger`.
Код проверяет совпадение модели, загруженной по точной версии, по alias и из скачанного checkpoint.
Повторная регистрация того же MLflow run использует существующую версию.
Кандидаты, checkpoint и соответствие данных проверяются до смены alias. При сбое фиксации
скрипт восстанавливает прежние alias и локальные результаты; ошибка отката сообщается явно.
Одновременные promotion из разных процессов не поддерживаются: выполнять их последовательно.

Для выбранной модели в API:

```powershell
$env:MODEL_PATH = 'artifacts/selected-export/current.json'
uv run --locked uvicorn mlops_my.api:app --host 127.0.0.1 --port 8000
```

В `releases/<version>/` рядом хранятся `model.onnx` и `model.json`. `current.json` выбирает версию.
API один раз читает указатель при старте и загружает согласованную пару из неизменяемого каталога.
При несовпадении SHA-256 API не стартует. Публикация не перезаписывает активные файлы по одному.
Стандартизация находится внутри ONNX, поэтому клиент передаёт исходные признаки.
Модель загружается один раз при старте: после замены файлов API нужно перезапустить.

## 9. Профилирование и Lightning autolog

```powershell
uv run --locked python -m mlops_my.profile
uv run --locked python -m mlops_my.train_autolog --epochs 5
```

Профилирование использует validation-батч до 32 объектов, 10 прогревов и 100 повторов.
`ms_per_batch` — среднее время батча. `positive_cpu_operator_allocations_bytes` — сумма
положительных собственных аллокаций CPU-операторов, а не RSS процесса и не пиковая RAM.
`artifacts/profile/trace.json` можно открыть в [Perfetto](https://ui.perfetto.dev/).

Lightning работает в отдельном эксперименте `synthetic-classifier-autolog`.
В нём есть train и validation, а test не используется. Этот пример показывает autolog;
основной отбор champion выполняется для ручных запусков из `synthetic-classifier`.

## 10. Изолированный инференс без PyTorch

Команды для отдельного PowerShell после создания ONNX:

```powershell
uv export --locked --only-group serve --no-hashes --no-emit-project -o artifacts/serve-requirements.txt
uv venv .venv-serve --python 3.12
uv pip sync --python .venv-serve/Scripts/python.exe artifacts/serve-requirements.txt
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
& .venv-serve/Scripts/python.exe scripts/check_runtime.py
& .venv-serve/Scripts/python.exe scripts/smoke_api.py
```

Проверка требует отсутствия `torch`, `mlflow`, `sklearn`, `matplotlib`, `onnx`.
Для исполнения достаточно ONNX Runtime; пакет `onnx` нужен только для экспорта.
На Linux интерпретатор находится в `.venv-serve/bin/python`.

## 11. Docker и Docker Compose

Образы собираются отдельно. BuildKit кеширует установку зависимостей; исходники копируются
после файлов окружения. Инференс работает от непривилегированного пользователя и получает
модель через том только для чтения.

```powershell
docker build -t mlops-my-train:local -f Dockerfile.train .
docker build -t mlops-my-inference:local -f Dockerfile.inference .
docker volume create mlops-my-models
docker run --rm -v mlops-my-models:/models mlops-my-train:local
docker run --rm -p 127.0.0.1:8000:8000 -v mlops-my-models:/models:ro mlops-my-inference:local
```

В первом контейнере создаётся ONNX с metadata, второй обслуживает HTTP-запросы.
Для проверки размера и повторного кеширования:

```powershell
docker image inspect --format '{{.Size}}' mlops-my-train:local mlops-my-inference:local
docker build --progress=plain -t mlops-my-inference:local -f Dockerfile.inference .
```

Compose выполняет весь контейнерный сценарий:

```powershell
$env:MLFLOW_GIT_COMMIT = git rev-parse HEAD
docker compose up --build -d --wait --wait-timeout 600
docker compose ps -a
Invoke-RestMethod http://127.0.0.1:8000/health
```

Порядок: готовый MLflow → успешное обучение → готовый API.
Внутри сети используется `http://mlflow:5000`; в браузере MLflow доступен на
<http://127.0.0.1:5001>. Код завершившегося контейнера `train` должен быть **0**.

Проверка сохранности модели и MLflow после пересоздания контейнеров:

```powershell
$before = (Invoke-RestMethod http://127.0.0.1:8000/health).model_sha256
docker compose up -d --wait --force-recreate --no-deps inference mlflow
$after = (Invoke-RestMethod http://127.0.0.1:8000/health).model_sha256
$before -eq $after
```

Dev-режим с autoreload исходников API:

```powershell
docker compose -f compose.yaml -f compose.dev.yaml up --build -d
```

Остановка с сохранением томов: `docker compose down`.
Команда `docker compose down -v` дополнительно удаляет модели и MLflow из именованных томов.
Для обучения новой конфигурации изменить `params.yaml`, затем выполнить:

```powershell
docker compose stop inference
docker compose up --build --force-recreate --no-deps train
docker compose up -d --wait --force-recreate --no-deps inference
```

Перед запуском нового инференса убедиться, что обучение завершилось успешно.
Если контейнер не готов: `docker compose logs mlflow train inference`.

## 12. Kubernetes в kind

При установленных Docker, kind и kubectl:

```powershell
uv run --locked python scripts/kind_demo.py
```

Скрипт автоматически:

1. Создаёт кластер `mlops-lab` с host mount `artifacts/kind/storage`.
2. Обучает две действительно разные модели v1 и v2.
3. Собирает базовый образ инференса и два образа с ONNX, загружает их в kind.
4. Запускает Deployment из трёх реплик и ClusterIP Service.
5. Проверяет запрос через отдельный клиентский Pod и замену удалённого Pod.
6. Масштабирует Deployment до пяти реплик.
7. Обновляет модель до v2, проверяет версию, делает rollback до v1 и проверяет её снова.
8. Создаёт отдельный namespace, ConfigMap, Secret, StorageClass, PV, PVC, квоты и лимиты.
9. Проверяет 401 без ключа, 200 с ключом и сохранение SHA-256 модели после замены Pod.

Результат записывается в `artifacts/kind/verification.json`.
Сценарий использует 8 признаков. Повторный запуск с уже собранными образами:

```powershell
uv run --locked python scripts/kind_demo.py --skip-build
```

Для ручных команд в текущем PowerShell:

```powershell
$env:KUBECONFIG = Join-Path (Get-Location) 'artifacts/kind/kubeconfig'
kubectl -n mlops-my get pods
kubectl -n mlops-my rollout history deployment/classifier
kubectl -n mlops-config get pvc
kubectl -n mlops-config get resourcequota,limitrange
```

ConfigMap задаёт пути и `DEPLOYMENT_LABEL`. Эта метка описывает развёртывание;
реальная версия и SHA-256 модели берутся из `model.json`.
Настройки среды перечитываются после перезапуска Deployment:

```powershell
kubectl -n mlops-config create configmap classifier-settings --from-literal=MODEL_PATH=/models/current.json --from-literal=DEPLOYMENT_LABEL=updated-config --dry-run=client -o yaml | kubectl apply -f -
kubectl -n mlops-config rollout restart deployment/classifier
kubectl -n mlops-config rollout status deployment/classifier
```

Для наблюдения квоты можно запросить три реплики в namespace с лимитом два Pod:

```powershell
kubectl -n mlops-config scale deployment/classifier --replicas=3
kubectl -n mlops-config get pods
kubectl -n mlops-config get events --field-selector reason=FailedCreate
kubectl -n mlops-config scale deployment/classifier --replicas=1
```

InitContainer заполняет PVC при первом запуске. Уже существующая согласованная пара
модель/metadata сохраняется при перезапуске; обновление образа initContainer само по себе её не заменяет.
PV привязан к узлу `mlops-lab-control-plane`; это пример для локального одноузлового кластера.
Скрипт не обещает нулевое число ошибок запросов во время rolling update.

Приостановка: `docker stop mlops-lab-control-plane`.
Продолжение: `docker start mlops-lab-control-plane`.
Удаление кластера: `kind delete cluster --name mlops-lab`.
Хостовая папка `artifacts/kind/storage` при этом сохраняется.

## 13. Бонус: Apache Airflow

Используется закреплённый образ **Apache Airflow 2.11.0 / Python 3.12**, PostgreSQL 16,
LocalExecutor, отдельный MLflow и отдельный venv для ML-зависимостей.
Версия выбрана для воспроизводимого учебного примера; это не утверждение о последней версии Airflow.
Архитектура контейнерного запуска опирается на
[официальную документацию Airflow 2.11](https://airflow.apache.org/docs/apache-airflow/2.11.0/howto/docker-compose/index.html).

```powershell
uv run --locked python scripts/init_airflow.py
docker compose --env-file .env.airflow -f compose.airflow.yaml config --quiet
docker compose --env-file .env.airflow -f compose.airflow.yaml up --build -d --wait --wait-timeout 600
```

Первый скрипт создаёт случайные ключи и пароли в `.env.airflow`; существующий файл не заменяет.
Файл исключён из Git и архива. При первом запуске инициализируется PostgreSQL и создаётся
пользователь **admin**. Его пароль — значение `AIRFLOW_ADMIN_PASSWORD` из локального `.env.airflow`.

Airflow UI: <http://127.0.0.1:8080>.
MLflow этого Compose-проекта: <http://127.0.0.1:5002>.
Порты привязаны к localhost. Обычный Compose и Airflow имеют разные имена проектов и тома.

Проверить загрузку DAG:

```powershell
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags list-import-errors
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags list
```

В UI включить DAG **synthetic_mlops** и нажать **Trigger DAG**.
Либо использовать CLI:

```powershell
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags unpause synthetic_mlops
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags trigger synthetic_mlops
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags list-runs -d synthetic_mlops
```

Задачи DAG:

| Задача | Действие |
|---|---|
| `generate` | Создать CSV |
| `prepare` | Создать фиксированные разбиения и scaler |
| `train_short` | Короткое обучение |
| `train_baseline` | Базовая конфигурация |
| `train_fast` | Повышенный learning rate |
| `select_champion` | Registry и checkpoint выбранной модели |
| `export_onnx` | Экспорт и проверка совпадения |
| `evaluate_test` | Test выбранной модели |
| `profile_cpu` | CPU-профилирование |
| `check_http_api` | Настоящие HTTP-запросы к временному Uvicorn |

Последние три задачи зависят от готового ONNX и могут выполняться параллельно.
Обучения идут последовательно. `max_active_runs=1` исключает одновременную запись двух
запусков DAG в общий каталог. Для задачи предусмотрен один повтор после ошибки.
Запуск — ручной, `schedule=None`; для расписания нужно изменить DAG и пересобрать образ.

Полный диагностический запуск без участия scheduler:

```powershell
docker compose --env-file .env.airflow -f compose.airflow.yaml exec airflow-scheduler airflow dags test synthetic_mlops
```

Не запускать этот диагностический прогон одновременно с обычным прогоном того же DAG.
Результаты находятся в именованном томе по пути `/opt/mlops/artifacts/airflow/`.
Для копирования на хост:

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
docker compose --env-file .env.airflow -f compose.airflow.yaml cp airflow-scheduler:/opt/mlops/artifacts/airflow artifacts/airflow-result
```

`check_http_api` поднимает сервер только на время проверки и завершает его.
Для постоянного API скопировать весь каталог `export`, включая `current.json` и `releases/`,
затем задать `MODEL_PATH` на скопированный `export/current.json` и запустить Uvicorn.
Копировать только указатель недостаточно: он ссылается на каталог версии.
DAG не выполняет развёртывание в Kubernetes автоматически.

Логи и остановка:

```powershell
docker compose --env-file .env.airflow -f compose.airflow.yaml logs airflow-init airflow-scheduler airflow-webserver
docker compose --env-file .env.airflow -f compose.airflow.yaml down
```

Тома PostgreSQL, MLflow, логов и ML-артефактов сохраняются. Дополнение `-v` удалит их.
Изменения DAG и ML-кода включаются в образ через повторный `up --build`.

## 14. Тесты, типы и CI

```powershell
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check src scripts tests
uv run --locked pytest --cov=src/mlops_my --cov-report=term-missing
uv run --locked python scripts/verify.py
```

Последняя команда объединяет проверки Python, DVC и настоящего HTTP API.
Для ZIP перед ней выполнить `scripts/init_git.py` из раздела DVC.
Контейнерная проверка добавляется флагом:

```powershell
uv run --locked python scripts/verify.py --containers
```

Проверяются воспроизводимость CSV и обучения, непересечение выборок, отсутствие утечки
в scaler, последний неполный батч, градиенты и обновление весов, переобучение одного батча,
checkpoint, Registry, ONNX, HTTP-валидация, ручной MLflow, Lightning и полный demo.
Property-based тесты генерируют разные размеры входов; metamorphic тест проверяет
инвариант стандартизации к добавлению постоянного смещения.

Покрытие измеряется для исходного `src/mlops_my`, а не для копий кода, которые MLflow
сохраняет в артефактах моделей. В `forward` есть точечные исключения ty для несовместимости
аннотаций базового `torch.nn.Module`; остальные проверки типов включены.
Проверенное покрытие строк — **91.84%**; порог успешной coverage-проверки — **90%**.

HTTP tracking server можно проверить отдельной командой после подготовки данных:

```powershell
uv run --locked python scripts/check_tracking_server.py
```

Она поднимает временный MLflow, обучает модель через HTTP, проверяет сохранённые артефакты
и завершает сервер. Постоянные локальные эксперименты не удаляются.

GitHub Actions автоматически выполняет Python-проверки и DVC на push и pull request.
В ручном запуске workflow можно включить `infrastructure`: тогда выполняются также
реальные Docker Compose и kind. Сам факт наличия workflow не означает, что удалённый CI
уже запускался: он начнёт работать после загрузки изменений в GitHub.

## 15. Что проверено при подготовке

Проверка: **15 декабря 2026 года**, Linux, Python 3.12.16, CPU.
Версии основного окружения закреплены в `uv.lock`.
Подробные результаты находятся в `reports/verification.json` и `reports/verification.md`.

| Конфигурация | Лучшая validation accuracy | Validation loss | Выбранная эпоха |
|---|---:|---:|---:|
| short: 4 эпохи, lr 0.001, hidden 8 | 85.00% | 0.498634 | 4 |
| baseline: 25 эпох, lr 0.01, hidden 32 | 100.00% | 0.024624 | 9 |
| fast: 35 эпох, lr 0.02, hidden 32 | 99.50% | 0.010148 | 32 |

Выбран baseline. На независимых 400 test-объектах: **accuracy 99.25% (397/400)**,
**loss 0.019238**. Максимальное расхождение логитов ONNX/PyTorch в проверенных батчах:
**3.82 × 10⁻⁶**, классы совпали. Время инференса зависит от машины и не является гарантией.

Проверены обучение, Registry, MLflow autolog, DVC, ONNX, настоящий HTTP API и изолированный
serve-инференс без PyTorch. Все **88 Python-тестов** прошли.
Проверяются три DVC-эксперимента, возврат к baseline с согласованными метриками и пропуск
вычислительных стадий при повторном repro. Стадия `track` при этом проверяет публикацию в MLflow. DVC push/pull восстановил данные, веса и метрики в новом клоне.
В предыдущем проходе 14 декабря все **10 задач Airflow DAG** выполнены в настоящем Airflow 2.11.0 через `airflow dags test`.
Это был локальный запуск с SQLite и отдельным ML-интерпретатором; контейнерный PostgreSQL
в этой среде не запускался.

В предыдущем проходе обе конфигурации Compose проверены командой `config --quiet`; dev-overlay также проверяется
отдельно. Все 12 Kubernetes-ресурсов прошли строгую проверку схем kubeconform.
Полноценные сборки Docker, запуск Compose, PostgreSQL и kind здесь **не выполнялись**:
среда не предоставляет Docker daemon. Для этих проверок подготовлены `verify.py --containers`,
`kind_demo.py`, Airflow Compose и отдельный CI-job. Проверка схем не заменяет запуск контейнеров.

### Проверки на Windows, 15–16 декабря 2026 года

Следующие результаты подтверждены выводом запусков на пользовательском ПК,
а не повторным запуском в Linux-среде подготовки:

| Проверка | Результат |
|---|---|
| Python, DVC и HTTP: `scripts/verify.py` | Все выбранные проверки завершились успешно после настройки временных путей |
| Docker Compose: `scripts/verify.py --containers --infrastructure-only` | Все выбранные проверки завершились успешно |
| Airflow и PostgreSQL: `scripts/verify.py --airflow --infrastructure-only` | Все выбранные проверки завершились успешно; сценарий проверяет загрузку DAG и успех 10 задач |
| Kubernetes: `scripts/kind_demo.py` | Сценарий дошёл до итогового JSON; без API-ключа HTTP 401, с ключом HTTP 200 |
| Постоянная модель в Kubernetes | SHA-256 до и после перезапуска совпадает |

SHA-256 модели в последнем Windows-прогоне:

```text
5749bdc8dbd89221eb6302f723310e1f038616467efeecf5278206bbeaca4d0e
```

Значение 91.84% выше относится к Linux-прогону. Точный процент Windows-покрытия
в предоставленном выводе не указан; успешный полный прогон означает прохождение
настроенного порога 90%. Хеши артефактов на разных платформах могут отличаться.
Отчёты в `reports/` описывают Linux-проверки; эта таблица дополняет их результатами Windows.
Запуск удалённого GitHub Actions этими результатами не подтверждён.

Успешно завершённые проверки повторять без изменений кода или окружения не требуется.
Остановка Compose сохраняет тома, если не добавлять `-v`. Доступность веб-интерфейсов
после проверки зависит от того, оставлены ли соответствующие сервисы запущенными.

## 16. Сохранение изменений в Git

Архив содержит каталог `MLops_my/` с кодом и документацией. В нём нет `.git`, `.venv`,
секретов, кешей и локальных баз. Для новой распаковки Git инициализируется командой
`uv run --locked python scripts/init_git.py`; в существующем клоне сохраняется его история.

После успешного прогона DVC файл `dvc.lock` может измениться: он содержит зависимости,
параметры и хеши результатов этапов. Перед сохранением проверить изменения:

```powershell
git status --short
git diff -- dvc.lock
```

Для сохранения обновлённой документации и состояния локального пайплайна:

```powershell
git add README.md dvc.lock
git commit -m "Document Windows verification and update DVC pipeline state"
git status --short
```

Публикация в GitHub выполняется отдельно после проверки настроенного remote и ветки.
Локальный коммит сам по себе не запускает GitHub Actions.

## 17. Надёжность публикации и переносимость моделей

| Проблема | Реализованное исправление |
|---|---|
| После DVC checkout не было запусков MLflow | Обучение отделено от идемпотентной публикации; `track` проверяет текущий backend при каждом repro |
| CPU PyTorch не находился по requirements модели | Указан официальный CPU-индекс и платформенные маркеры |
| Lightning-модель требовала исходный checkout | Код приложен к модели, runtime-зависимости перечислены явно |
| Изменённый NPZ принимался со старыми метаданными | SHA-256 всего NPZ проверяется до обучения, регистрации, экспорта и оценки |
| Alias champion менялся до проверки кандидата | Проверка до переключения; откат alias и локальных файлов при ошибке фиксации |
| Прерванная запись смешивала модель и metadata | Неизменяемые каталоги версий и атомарный `current.json` |

Для ручной публикации восстановленного обучения:

```powershell
uv run --locked python -m mlops_my.publication --training-dir artifacts/train --prepared data/prepared
```

Публикация в другой `MLFLOW_TRACKING_URI` создаёт соответствующий run в новом backend.
Повторная публикация исправного результата в тот же backend не создаёт дубликат и не меняет
кешированный checkpoint. Повреждённая публикация заменяется новым проверенным run; исходная
запись сохраняется с `publication_valid=false` для истории.

Переносимость MLflow-моделей проверяется без установленного исходного проекта.
Для установки сохранённых requirements через обычный pip дополнительный флаг не нужен.
При самостоятельном использовании `uv pip install -r requirements.txt` с дополнительным
официальным индексом следует добавить `--index-strategy unsafe-best-match`, чтобы uv выбирал
версии так же, как pip. Основной `uv sync --locked` уже использует явный CPU-индекс только для torch.

Проверки инфраструктуры:

```powershell
uv run --locked python scripts/verify.py --containers
uv run --locked python scripts/verify.py --airflow
```

Для проверки только инфраструктуры без повторного запуска Python-тестов добавить
`--infrastructure-only`. Airflow-проверка запускает PostgreSQL/MLflow/webserver/scheduler,
проверяет загрузку DAG и выполняет все десять задач. Выполнять её без одновременно запущенного
прогона этого DAG. Результат успешного запуска сохраняется в `artifacts/infrastructure-verification.json`.
В ручном GitHub Actions с флагом `infrastructure` добавлен отдельный job для Airflow.
Наличие этих проверок не означает, что контейнеры были запущены в среде подготовки архива:
фактический объём проверки указан в `reports/verification.json`.

Дополнительно закреплён регрессионный пример численной стандартизации: допуск среднего
учитывает точность float32 и отношение масштаба признаков к стандартному отклонению.
Это устраняет случайные падения property-теста на корректных округлениях.

## 18. Регрессионные проверки

| Найденная ошибка | Что изменено и как проверяется |
|---|---|
| Повреждённая MLflow-модель считалась опубликованной | До `reused=true` загружаются checkpoint и MLflow-модель; проверяются metadata, веса checkpoint и предсказания на validation. Новая публикация тоже проверяется до успешного завершения run |
| Источник менялся между хешированием и копированием | Хеши модели и metadata повторно вычисляются в staging; идентификатор версии строится по проверенным копиям. Изменение источника отклоняется до смены `current.json` |
| Registry видел только первые 1000 запусков | Поиск запусков и версий модели читает все страницы MLflow. В тесте создаётся 1001 настоящий завершённый run, включая слабый кандидат на второй странице |
| Модель на 1025 признаках не обслуживалась API | Убрана несогласованная граница HTTP-схемы. Размер входа проверяется по загруженной ONNX-модели. Обучение, экспорт и HTTP проверяются для 1024 и 1025 признаков |

Тесты повреждения MLflow проверяют отдельно удаление/порчу модели, удаление/порчу checkpoint
и подмену его весов. Восстановление выполняется без вызова обучения; следующая публикация
использует уже исправный run. Записи, отмеченные непригодными, не участвуют в ranking.

Тесты публикации моделируют изменение ONNX, metadata и обоих файлов во время копирования.
При отказе прежний указатель и прежняя модель остаются доступными, временные файлы удаляются.
Проверка API подтверждает HTTP 200 для правильной ширины и HTTP 422 для несовпадающей ширины.

Проверить исправления вместе с основным процессом:

```powershell
uv sync --locked
uv run --locked python scripts/verify.py
```

После обновления выполнить `dvc repro`, чтобы пересобрать изменившиеся стадии. Сервер API
загружает модель при старте; для применения новой опубликованной версии его нужно перезапустить.
Полный контейнерный Airflow/PostgreSQL и kind проверяются отдельно на машине с Docker;
проверки Python не заменяют запуск инфраструктуры.

Повторная проверка 15 декабря: **88 тестов, 0 ошибок**, покрытие **91.84%**.
Прошли `scripts/verify.py`, настоящий MLflow HTTP server, полный demo в чистой копии
без Git и HTTP-инференс в отдельном окружении serve без PyTorch/MLflow.
Подробности исправлений: `reports/second_audit_fixes.md`; фактические результаты:
`reports/verification.json`. Четырнадцать новых тестовых случаев добавлены к прежним 74.
