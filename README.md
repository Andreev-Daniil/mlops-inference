# mlops-inference — Timestral-5M в Kubernetes

Учебный проект (ДЗ1 + ДЗ2 курса MLOps): inference-сервис для модели прогнозирования
временных рядов **[onnx-community/Timestral-5M-ONNX](https://huggingface.co/onnx-community/Timestral-5M-ONNX)**
(Mistral AI, 5M параметров, 21 МБ ONNX), развёрнутый в Kubernetes.

- Контракт: **KServe Open Inference Protocol v2** (REST).
- Зависимости строго из разрешённого списка: `fastapi`, `uvicorn`, `onnx`
  (инференс через `onnx.reference`, ~0.06 с/запрос; numpy — транзитивная зависимость onnx).
- Препроцессинг Timestral (каузальная per-patch нормализация в float64, asinh, two-stream
  masks, квантильная денормализация, symmetric averaging) портирован на чистый numpy
  из upstream `mistralai/timestral` (Apache-2.0) и `reference/core.py` экспорта.
- Образы публикуются в **ghcr.io/andreev-daniil/mlops-inference** через GitHub Actions
  (buildx, SBOM + provenance), размер < 1 ГБ.

## Эндпоинты

| Эндпоинт | Назначение |
|---|---|
| `GET /v2/health/live` | liveness |
| `GET /v2/health/ready` | readiness (200 после загрузки модели) |
| `GET /v2` | метаданные сервера |
| `GET /v2/models/timestral-5m` | сигнатуры входов/выходов модели |
| `GET /v2/models/timestral-5m/ready` | готовность модели |
| `POST /v2/models/timestral-5m/infer` | OIP inference: тензоры → нормализованные квантили |
| `POST /forecast` | удобный прогноз: `{"context": [512 чисел]}` или `{"entity_id": "series-sine"}` (признаки из БД) → квантили в исходном масштабе |
| `GET /metadata` | MODEL_NAME / MODEL_PATH / версия образа (для ДЗ2) |

Входы `infer` (см. `GET /v2/models/timestral-5m`): `scaled` FP32 [R,512], `missing` FP32 [R,512],
`time_mask` BOOL [R,1,17,17], `variate_mask` BOOL [17,1,R,R], `positions` INT64 [R,17].
Выход: `preds` FP32 [R,32,21] — 21 квантиль (0.01…0.99) на 32 шага прогноза.
Невалидные запросы получают `400 {"error": ...}`, неизвестная модель — `404`.

## Сборка и публикация

```bat
docker build --build-arg IMAGE_VERSION=v1 -t ghcr.io/andreev-daniil/mlops-inference:v1 .
docker build --build-arg IMAGE_VERSION=v2 -t ghcr.io/andreev-daniil/mlops-inference:v2 .
```

CI: `.github/workflows/build.yml` — на push в `main` собирает обе версии (matrix v1/v2)
и пушит в GHCR с SBOM/provenance. Версия образа попадает в метаданные (`IMAGE_VERSION`).

## Развёртывание (ДЗ2)

```bat
kubectl apply -f k8s\addons\metrics-server.yaml   :: один раз на кластер, нужен для HPA
kubectl create namespace hw2
kubectl apply -k k8s\ -n hw2
kubectl rollout status deployment/inference -n hw2
```

Состав манифестов (`k8s/`):

- `deployment.yaml` — Deployment **inference**: 2 реплики, зафиксированный тег `:v1`,
  requests cpu=100m/mem=256Mi, limits cpu=500m/mem=512Mi, readiness/liveness пробы,
  PVC `inference-data` смонтирован в `/data` **readOnly** в обе реплики.
- `service.yaml` — ClusterIP **inference** (80 → 8000), DNS `inference.<ns>.svc.cluster.local`.
- `configmap.yaml` — **inference-config**: `MODEL_NAME`, `MODEL_PATH` (envFrom).
- `pvc.yaml` — **inference-data** (1Gi).
- `job.yaml` — **model-download**: скачивает `model.onnx` с HuggingFace на PVC
  (fallback — копия, запечённая в образ).
- `hpa.yaml` — HPA **inference**: CPU 50%, 2–3 реплики.
- `secret.yaml` — **inference-db**: креды Postgres.
- `feature-db.yaml` — Postgres 16 (md5-auth) + Service **feature-db** + сид двух рядов
  (`series-sine`, `series-trend`, по 512 точек).
- `check.yaml` — транспорт http, порт 8000, пути, пример запроса, выбранные доп. задания.
- `examples/` — `infer.json` (OIP), `forecast.json` (entity_id), `forecast-context.json`.

Доступ к базе признаков реализован минимальным клиентом на stdlib (`app/pg.py`,
MD5-auth + simple query protocol) — без psycopg, чтобы остаться в рамках списка зависимостей.

## Примеры запросов

```bat
kubectl port-forward -n hw2 svc/inference 8090:80 --address 127.0.0.1

curl http://127.0.0.1:8090/metadata
curl http://127.0.0.1:8090/v2/models/timestral-5m

curl -X POST http://127.0.0.1:8090/v2/models/timestral-5m/infer -H "Content-Type: application/json" -d @k8s\examples\infer.json

curl -X POST http://127.0.0.1:8090/forecast -H "Content-Type: application/json" -d @k8s\examples\forecast.json
```

DNS из отдельного Pod:

```bat
kubectl run dns-test -n hw2 --rm -it --restart=Never --image=curlimages/curl:8.11.1 --image-pull-policy=IfNotPresent --command -- curl -s http://inference.hw2.svc.cluster.local/v2
```

## Проверки ДЗ2

1. Реплики/версия/ресурсы: `kubectl get deploy inference -n hw2`.
2. DNS + port-forward: примеры выше.
3. ConfigMap: сменить `MODEL_NAME` + `kubectl rollout restart deployment/inference -n hw2` → `/metadata` меняется.
4. PVC + Job: `kubectl logs job/model-download -n hw2`; новые реплики читают тот же `/data/model.onnx`.
5. Пробы: удаление Pod → Deployment восстанавливает две Ready-реплики.
6. [+1] Обновление/откат:
   ```bat
   kubectl set image deployment/inference inference=ghcr.io/andreev-daniil/mlops-inference:v2 -n hw2
   curl http://127.0.0.1:8090/metadata   :: version=v2
   kubectl rollout undo deployment/inference -n hw2
   curl http://127.0.0.1:8090/metadata   :: version=v1
   ```
7. [+1] HPA: нагрузка Pod'ом с циклом запросов → 3 реплики, после снятия → 2.
8. [+1] База признаков:
   ```bat
   kubectl exec -n hw2 deploy/feature-db -- psql -U inference -d features -c "UPDATE features SET context = replace(context, '50.0', '80.0') WHERE entity_id = 'series-sine';"
   :: /forecast {"entity_id":"series-sine"} сдвигается вверх
   ```

## Локальные тесты

```bat
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe model_ref\test_port.py       :: точность numpy-порта
.venv\Scripts\python.exe model_ref\test_contract.py   :: 30 проверок OIP-контракта (нужен запущенный сервис на 8091)
```

## Лицензии

- Веса модели: Mistral AI modified MIT (см. репозиторий модели), attribution «2026 — Mistral AI».
- Upstream-код препроцессинга: Apache-2.0 (`mistralai/timestral`), референсные файлы в `model_ref/`.
