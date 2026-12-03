# Arabica coffee quality classification (MLSecOps)

This repository contains my MLSecOps course assignment (`NKXML1HMLF`, Roland Tanácsi / `HCY41E`). It trains and serves a binary classifier on the CQI Arabica Coffee Quality dataset (`Is_Specialty = 1` when SCA score >= 80.0, `0` below 80.0) using physical and harvest attributes known before cupping.

The project runs on Python 3.11 with Scikit-learn, LightGBM, MLflow, FastAPI, Pydantic, EvidentlyAI, Streamlit, DVC, Docker Compose, and GitHub Actions.

## 1. System architecture

Domain and ML code live under `src/coffee_quality/`, separate from the FastAPI routes, drift monitoring module, and the thin Streamlit UI in `frontend/`. Under Docker Compose, the three containers (`coffee-mlflow`, `coffee-api`, and `coffee-frontend`) communicate over the `coffee-network` bridge network.

```mermaid
flowchart LR
    DVC["DVC Pointer\n(data/raw/dataset.csv.dvc)"] --> Clean["Data Ingestion & Sanitization\n(loader.py / cleaner.py)"]
    Clean --> Train["Training Pipeline\n(trainer.py / baseline.py)"]
    Train --> MLflow["MLflow Tracking & Registry\n(:5000 / sqlite:///mlflow.db)"]
    MLflow --> Gate["Cryptographic Verification Gate\n(SHA-256 / HMAC Manifest)"]
    Gate --> API["FastAPI Serving Service\n(:8000)"]
    API --> Audit["Append-Only JSONL Audit Log\n(data/audit/audit.jsonl)"]
    Audit --> Drift["EvidentlyAI Drift Engine\n(monitoring/drift.py)"]
    API --> Streamlit["Streamlit Dashboard\n(:8501)"]
    Drift --> API
```

## 2. Dataset and leakage checks

Raw data in [`data/raw/dataset.csv`](data/raw/dataset.csv) contains 1,310 rows across 11 columns (1,130 Specialty, 180 Commercial) and is tracked with DVC via [`data/raw/dataset.csv.dvc`](data/raw/dataset.csv.dvc) (MD5 `acd279cb71a4808083434b0c01c84c1c`). Running [`scripts/export_processed_dataset.py`](scripts/export_processed_dataset.py) applies the cleaning rules and exports [`data/processed/arabica_cleaned_specialty.csv`](data/processed/arabica_cleaned_specialty.csv) with 1,263 deduplicated rows (1,084 Specialty or 85.8%, and 179 Commercial or 14.2%).

### Predictive features (pre-cupping)

| Feature | Type | Cleaning and encoding |
| :--- | :--- | :--- |
| `Country.of.Origin` | Categorical | Missing values filled with `"Unknown"`, one-hot encoded (`handle_unknown="ignore"`) |
| `Variety` | Categorical | Filled with `"Unknown"`, one-hot encoded |
| `Processing.Method` | Categorical | Filled with `"Unknown"`, one-hot encoded |
| `Color` | Categorical | Filled with `"Unknown"`, one-hot encoded |
| `altitude_mean_meters` | Float | Filtered to `[0.0, 4000.0]`; median-imputed (`~1310.6 m`), `RobustScaler` |
| `Moisture` | Float | Bounded to `[0.0, 1.0]`; median-imputed, `RobustScaler` |
| `Category.One.Defects` | Integer | Values `>= 0`; missing filled with `0`, `RobustScaler` |
| `Category.Two.Defects` | Integer | Values `>= 0`; missing filled with `0`, `RobustScaler` |
| `Quakers` | Integer | Values `>= 0`; missing filled with `0`, `RobustScaler` |
| `Grading.Date` | ISO Date | Normalized to `YYYY-MM-DD`; split into `grading_year` and `grading_month` |

### Leakage prevention

Cupping sub-scores (`Aroma`, `Flavor`, `Aftertaste`, `Acidity`, `Body`, `Balance`, `Uniformity`, `Clean.Cup`, `Sweetness`, `Cupper.Points`, `Total.Cup.Points`) are excluded upstream so predictions rely only on physical and cultivation data collected prior to cupping. Both `CoffeeFeatures` and `CoffeePredictionInput` configure Pydantic with `extra="forbid"`, causing requests with extra or leaky fields to fail with HTTP `422`.

## 3. Model training and evaluation

Training in `src/coffee_quality/models/trainer.py` fixes `random_state=42` and evaluates models with an 80/20 stratified holdout split plus 5-fold stratified cross-validation to handle the ~6:1 class imbalance without synthetic oversampling. Every run logs parameters, CV means and standard deviations, holdout metrics, confusion matrix JSON diagnostic files, and cloudpickle-serialized pipelines to MLflow under experiment `coffee-quality-evaluation`.

### Recorded benchmark results (`mlflow.db`)

| Model (`class_weight="balanced"`) | CV ROC-AUC | CV Macro-F1 | Holdout ROC-AUC | Holdout Macro-F1 | Holdout Accuracy | Commercial Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `LogisticRegression` (Baseline) | `0.7571 +/- 0.0478` | `0.5881 +/- 0.0295` | `0.7780` | `0.6053` | `0.7194` | `0.6389` |
| `RandomForestClassifier` (`n_estimators=100`) | `0.7911 +/- 0.0289` | `0.6644 +/- 0.0459` | `0.8241` | `0.6684` | `0.8419` | `0.4167` |

`lightgbm` (`LGBMClassifier`) is also available through `POST /train` (`model_type="lightgbm"`). When `register_as_champion=True`, the pipeline registers the candidate under `coffee-quality-model`, moves the `champion` alias to it, and swaps the active model in FastAPI memory without restarting the service.

## 4. Security controls

| Risk | Control | Code and test coverage |
| :--- | :--- | :--- |
| Untrusted model deserialization | Checks SHA-256 (and optional HMAC-SHA256) in the manifest with `hmac.compare_digest` before calling `cloudpickle.load` | `src/coffee_quality/security/integrity.py`, `tests/security/test_integrity.py` |
| Feature injection and data leakage | Pydantic models enforce `extra="forbid"`, numeric range bounds, and date parsing; invalid batches fail with HTTP `422` | `src/coffee_quality/data/schema.py`, `src/coffee_quality/api/schemas.py`, `tests/api/test_predict.py` |
| Secrets in code or audit logs | `gitleaks` runs in pre-commit and CI; `redact_sensitive_data()` masks credential keys before writing JSONL logs; `.env` is ignored in Git | `.pre-commit-config.yaml`, `.github/workflows/ci.yaml`, `src/coffee_quality/api/audit.py` |
| Container privilege escalation | Multi-stage `Dockerfile` excludes build tools from the final image and runs as non-root `appuser` (`UID/GID 10001`, `/sbin/nologin`) | `Dockerfile`, `.dockerignore` |
| Resource exhaustion and concurrent `/train` calls | Batches are capped at 500 items, payload size defaults to 1 MB (`max_request_payload_bytes`), and a non-blocking `threading.Lock` returns HTTP `409` on overlapping training runs | `src/coffee_quality/api/routes/train.py`, `tests/api/test_train.py` |
| Error detail leakage and response headers | Global handler returns a generic HTTP `500` message while logging tracebacks server-side; middleware attaches `X-Content-Type-Options`, `X-Frame-Options`, `X-XSS-Protection`, and HSTS headers | `src/coffee_quality/api/app.py`, `tests/integration/test_api_integration.py` |

## 5. Running the project

Prerequisites: Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) for local runs, or Docker Engine and Docker Compose v2 for containers.

### Docker Compose

```bash
docker compose up --build
```

Once healthchecks turn green, open:
- Streamlit dashboard: `http://localhost:8501`
- FastAPI Swagger UI: `http://localhost:8000/docs`
- FastAPI health endpoint: `http://localhost:8000/health`
- MLflow tracking UI: `http://localhost:5000`

Stop and remove the containers:

```bash
docker compose down
```

### Local setup

```powershell
# 1. Create virtual environment and install pinned dependencies
uv venv --python 3.11
uv pip install -r requirements.txt
uv pip install -e . --no-deps

# 2. Optional: initialize local config overrides
copy .env.example .env

# 3. Run training pipeline (logs to sqlite:///mlflow.db and registers 'champion')
uv run python -m coffee_quality.models.trainer

# 4. Export sanitized preprocessed dataset CSV
uv run python scripts/export_processed_dataset.py

# 5. Start MLflow UI, FastAPI API, and Streamlit frontend (separate terminals)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
uv run uvicorn coffee_quality.api.app:app --host 0.0.0.0 --port 8000
uv run streamlit run frontend/streamlit_app.py --server.port 8501
```

## 6. REST API reference

| Method | Endpoint | Behavior |
| :--- | :--- | :--- |
| `GET` | `/` | Returns service metadata (`service`, `version`, `docs_url`, `health_url`) |
| `GET` | `/health` | Readiness probe reporting `model_loaded`, `model_alias`, `app_env`, and UTC timestamp |
| `POST` | `/predict` | Scores 1 to 500 coffee samples, sets `X-Request-ID`, and appends inputs and outputs to `audit.jsonl` |
| `POST` | `/train` | Runs training and CV, promotes `champion`, and updates the in-memory model |
| `GET` | `/monitoring/drift` | Evaluates EvidentlyAI `DataDriftPreset` metrics on recent `audit.jsonl` records against the baseline |
| `GET` | `/monitoring/drift/html` | Returns the standalone HTML EvidentlyAI drift report |

### Example requests

```bash
# Check service health
curl -s http://localhost:8000/health

# Trigger training & promote champion model
curl -s -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "random_forest", "register_as_champion": true}'

# Run batch inference
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "Country.of.Origin": "Ethiopia",
        "Variety": "Typica",
        "Processing.Method": "Washed / Wet",
        "Color": "Green",
        "altitude_mean_meters": 1950.0,
        "Moisture": 0.11,
        "Category.One.Defects": 0,
        "Category.Two.Defects": 1,
        "Quakers": 0,
        "Grading.Date": "2022-04-12"
      }
    ]
  }'
```

[`scripts/test_api.sh`](scripts/test_api.sh) and [`scripts/test_client.py`](scripts/test_client.py) provide scripted verification against all endpoints.

## 7. Tests, quality checks, and CI

Every change runs against [`.pre-commit-config.yaml`](.pre-commit-config.yaml) locally and [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml) on push or pull request. The CI workflow splits into three jobs:

- `Code Quality & Security Gate`: pre-commit file checks, `gitleaks/gitleaks-action@v2`, `flake8` (line length 120, <= 1% error cap), and `pyright src` (strict mode with unknown-type relaxations configured in `pyproject.toml`, 0 errors).
- `Test Suite & 95% Coverage Gate`: runs `pytest --cov=src --cov=tests --cov-fail-under=95`.
- `Docker Container Build & Validation`: checks `docker compose config`, builds the image with Buildx, starts a container, and polls `/health` for HTTP `200`.

### Local verification commands

```powershell
uv run pytest --cov=src --cov=tests --cov-report=term-missing --cov-fail-under=95
uv run flake8
uv run pyright src
uv run pre-commit run --all-files

# Validate deliverables and package Moodle upload ZIP in dist/
uv run python scripts/export_processed_dataset.py
uv run python scripts/package_moodle_submission.py
```

## 8. Repository structure

```text
.
├── .github/workflows/ci.yaml              # 3-job automated CI pipeline
├── data/
│   ├── raw/
│   │   ├── dataset.csv                    # Raw CQI Arabica dataset (DVC-tracked)
│   │   └── dataset.csv.dvc                # DVC MD5 pointer
│   └── processed/
│       └── arabica_cleaned_specialty.csv  # Sanitized dataset deliverable
├── docs/
│   ├── mlsecops_ff_summary_hcy41e_hu.pdf  # Exported Hungarian summary PDF deliverable
│   ├── moodle_summary_hcy41e.md           # Editable Hungarian summary Markdown source
│   └── screenshots/                       # Live execution screenshots (MLflow, API, Docker, Streamlit)
├── frontend/
│   └── streamlit_app.py                   # Thin Streamlit UI communicating exclusively via REST API
├── scripts/
│   ├── export_processed_dataset.py        # Generates sanitized processed CSV deliverable
│   ├── package_moodle_submission.py       # Validates deliverables and builds Moodle ZIP bundle
│   ├── test_api.sh                        # Shell curl API verification script
│   └── test_client.py                     # Standalone Python verification client
├── src/coffee_quality/
│   ├── config.py                          # Pydantic typed Settings loaded from env/.env
│   ├── data/                              # loader.py, cleaner.py, schema.py
│   ├── features/                          # preprocessor.py (ColumnTransformer + DateFeatureExtractor)
│   ├── models/                            # baseline.py, evaluator.py, registry.py, trainer.py
│   ├── security/                          # integrity.py (SHA-256 / HMAC signing & safe_load_model)
│   ├── api/                               # app.py, schemas.py, dependencies.py, audit.py, routes/
│   └── monitoring/                        # drift.py (EvidentlyAI DataDriftPreset & pandas 3.x shim)
├── tests/
│   ├── unit/                              # Unit tests covering modules, scripts, and frontend helpers
│   ├── api/                               # FastAPI TestClient route tests
│   ├── security/                          # Artifact integrity & tampering tests
│   └── integration/                       # End-to-end API lifecycle & OWASP header tests
├── .dockerignore
├── .env.example
├── .flake8
├── .pre-commit-config.yaml
├── compose.yaml
├── Dockerfile
├── pyproject.toml
├── README.md
└── requirements.txt
```

## 9. Limitations and design notes

- Airflow is not included in `compose.yaml`. Running Airflow adds several containers and high memory usage on a single development machine; `POST /train` (protected by a concurrency lock) and the Streamlit UI trigger retraining runs instead.
- Roughly 13.7% of raw rows (`180/1,310`) score under 80.0 SCA points (`Commercial`). Even with `class_weight="balanced"`, pre-roast attributes alone carry moderate signal (`RandomForest` holdout Commercial F1 is `0.4286`), so borderline lots still require sensory cupping.
- FastAPI endpoints have no built-in API key or OAuth check. They assume local execution, internal `coffee-network` traffic, or a TLS reverse proxy handling authentication in front.
- Inference events append to `data/audit/audit.jsonl` without log rotation, and `DriftDetector` reloads the cleaned baseline CSV from `data/raw/dataset.csv` on every drift check.

## 10. Runtime screenshots

Screenshots from the containerized stack are saved in [`docs/screenshots/`](docs/screenshots/).

### MLflow tracking and model registry (`localhost:5000`)

![MLflow Dashboard](docs/screenshots/01_mlflow_dashboard.png)

### FastAPI inference verification (`localhost:8000/docs`)

![FastAPI Swagger Predict Response](docs/screenshots/02_api_swagger_predict.png)

### Docker Compose containers (`docker compose ps`)

![Docker Compose Containers](docs/screenshots/03_docker_containers.png)

### Streamlit and EvidentlyAI drift dashboard (`localhost:8501`)

![Streamlit EvidentlyAI Drift Dashboard](docs/screenshots/04_streamlit_evidently_drift.png)

## 11. AI assistance

I used an AI coding assistant during development as a pair-programming tool for scaffolding boilerplate modules, drafting unit tests, debugging CI and Docker setup quirks, and editing documentation. I handled the architecture, data-leakage boundaries, local and container verification, and git history myself.
