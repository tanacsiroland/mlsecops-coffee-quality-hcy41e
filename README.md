# Arabica Coffee Quality Classification Platform (MLSecOps)

End-to-end, reproducible MLSecOps system for supervised binary classification of Arabica coffee specialty grade (`Is_Specialty`), developed for the MLSecOps course (`NKXML1HMLF`).

- **Author**: Roland Tanácsi (`HCY41E`)
- **Dataset**: CQI Arabica Coffee Quality Database (curated raw records, pre-cupping attributes only)
- **ML Task**: Binary classification (`1` = Specialty Grade with SCA score >= 80.0; `0` = Commercial Grade < 80.0)
- **Core Stack**: Python 3.11, Scikit-learn, LightGBM, MLflow, FastAPI, Pydantic, EvidentlyAI, Streamlit, DVC, Docker Compose, GitHub Actions

---

## 1. System Architecture

The system separates domain/ML logic (`src/coffee_quality/`) from web serving (`api/`), experiment tracking (`mlflow`), monitoring (`monitoring/`), and visualization (`frontend/`). In containerized deployments, all three services communicate over an isolated Docker bridge network (`coffee-network`).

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

### Runtime Services

| Service | Container Name | Port | Purpose |
| :--- | :--- | :--- | :--- |
| **MLflow Server** | `coffee-mlflow` | `5000` | Experiment tracking UI, metric history, and Model Registry (`champion` alias) |
| **FastAPI Service** | `coffee-api` | `8000` | Validated REST inference (`/predict`), retraining (`/train`), drift endpoints, and Swagger UI (`/docs`) |
| **Streamlit UI** | `coffee-frontend` | `8501` | Interactive single-lot grading, batch CSV scoring, drift visualization, and retraining controls |

---

## 2. Dataset & Anti-Leakage Design

- **Source & Versioning**: Raw dataset [`data/raw/dataset.csv`](data/raw/dataset.csv) (`1,310` rows x `11` columns: `1,130` Specialty / `180` Commercial) is decoupled from Git large-file history and tracked via [`data/raw/dataset.csv.dvc`](data/raw/dataset.csv.dvc) (MD5: `acd279cb71a4808083434b0c01c84c1c`).
- **Preprocessed Deliverable**: Running [`scripts/export_processed_dataset.py`](scripts/export_processed_dataset.py) executes the production cleaning pipeline and exports [`data/processed/arabica_cleaned_specialty.csv`](data/processed/arabica_cleaned_specialty.csv) (`1,263` deduplicated records: `1,084` Specialty `85.8%`, `179` Commercial `14.2%`).

### Predictive Feature Schema (10 Pre-Cupping Attributes)

| Feature | Type | Domain Rules / Sanitization |
| :--- | :--- | :--- |
| `Country.of.Origin` | Categorical | Missing stripped/imputed to `"Unknown"`, one-hot encoded (`handle_unknown="ignore"`) |
| `Variety` | Categorical | Missing imputed to `"Unknown"`, one-hot encoded |
| `Processing.Method` | Categorical | Missing imputed to `"Unknown"`, one-hot encoded |
| `Color` | Categorical | Missing imputed to `"Unknown"`, one-hot encoded |
| `altitude_mean_meters` | Float | Physical elevation bounded to `[0.0, 4000.0]`; median-imputed (`~1310.6 m`), `RobustScaler` |
| `Moisture` | Float | Green bean moisture ratio bounded to `[0.0, 1.0]`; median-imputed, `RobustScaler` |
| `Category.One.Defects` | Integer | Primary defects `>= 0`; imputed with `0`, `RobustScaler` |
| `Category.Two.Defects` | Integer | Secondary defects `>= 0`; imputed with `0`, `RobustScaler` |
| `Quakers` | Integer | Unripe bean count `>= 0`; imputed with `0`, `RobustScaler` |
| `Grading.Date` | ISO Date | Normalized to `YYYY-MM-DD`; decomposed into `grading_year` and `grading_month` |

### Leakage Prevention
Post-roast cupping sub-scores (`Aroma`, `Flavor`, `Aftertaste`, `Acidity`, `Body`, `Balance`, `Uniformity`, `Clean.Cup`, `Sweetness`, `Cupper.Points`, `Total.Cup.Points`) are excluded upstream so the model predicts quality purely from physical and cultivation properties known before tasting. Pydantic models enforce `extra="forbid"` (`CoffeeFeatures`, `CoffeePredictionInput`) to reject unexpected or leaky fields at runtime.

---

## 3. Model Training & Evaluation

Training pipelines (`src/coffee_quality/models/trainer.py`) use a deterministic `random_state=42`, 80/20 stratified holdout split, and 5-fold stratified cross-validation to handle the ~6:1 class imbalance without synthetic oversampling leakage. Every run logs parameters, CV means/standard deviations, holdout metrics, confusion matrix JSON diagnostics, and cloudpickle-serialized pipelines to MLflow under experiment `coffee-quality-evaluation`.

### Recorded Benchmark Results (`mlflow.db`)

| Model (`class_weight="balanced"`) | CV ROC-AUC | CV Macro-F1 | Holdout ROC-AUC | Holdout Macro-F1 | Holdout Accuracy | Commercial Recall |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `LogisticRegression` (Baseline) | `0.7571 +/- 0.0478` | `0.5881 +/- 0.0295` | `0.7780` | `0.6053` | `0.7194` | `0.6389` |
| `RandomForestClassifier` (`n_estimators=100`) | `0.7911 +/- 0.0289` | `0.6644 +/- 0.0459` | `0.8241` | `0.6684` | `0.8419` | `0.4167` |

Support for `lightgbm` (`LGBMClassifier`) is also implemented and selectable via `POST /train` (`model_type="lightgbm"`). Upon completion with `register_as_champion=True`, the candidate is registered as `coffee-quality-model`, assigned alias `champion`, and hot-reloaded into FastAPI memory with zero downtime.

---

## 4. Security & MLSecOps Controls

| Threat / Risk | Implemented Control | Implementation & Evidence |
| :--- | :--- | :--- |
| **Untrusted Model Deserialization (Pickle RCE)** | Mandatory cryptographic SHA-256 (and optional HMAC-SHA256) manifest check using constant-time `hmac.compare_digest` before `cloudpickle.load` | `src/coffee_quality/security/integrity.py`, `tests/security/test_integrity.py` |
| **Feature Injection & Data Leakage** | Strict Pydantic schema validation (`extra="forbid"`, physical range constraints, ISO date parsing) rejecting invalid batches with HTTP `422` | `src/coffee_quality/data/schema.py`, `src/coffee_quality/api/schemas.py`, `tests/api/test_predict.py` |
| **Secret Exposure in Code or Audit Logs** | Pre-commit & CI `gitleaks` scanning; recursive `redact_sensitive_data()` masking credential keys before JSONL write; `.env` ignored in Git | `.pre-commit-config.yaml`, `.github/workflows/ci.yaml`, `src/coffee_quality/api/audit.py` |
| **Container Privilege Escalation** | Multi-stage `Dockerfile` isolating build tools from runtime; execution as unprivileged `appuser` (`UID/GID 10001`, `/sbin/nologin`); `.dockerignore` hygiene | `Dockerfile`, `.dockerignore` |
| **Resource Exhaustion / Retraining Races** | Batch cap (`max_length=500`), configurable `max_request_payload_bytes` (`1 MB`), and non-blocking `threading.Lock` returning HTTP `409` on concurrent `/train` | `src/coffee_quality/api/routes/train.py`, `tests/api/test_train.py` |
| **Information Leakage & Browser Hardening** | Global exception handler scrubbing stack traces from HTTP `500` responses; OWASP security headers (`nosniff`, `DENY`, `HSTS`) | `src/coffee_quality/api/app.py`, `tests/integration/test_api_integration.py` |

---

## 5. Quickstart & Reproducibility

### Prerequisites
- Python `3.11+` and [`uv`](https://docs.astral.sh/uv/) (for local runs)
- Docker Engine and Docker Compose v2 (for containerized stack)

### Option A: Single-Command Docker Compose Stack (Recommended)

```bash
docker compose up --build
```

Once healthchecks report green:
- **Streamlit Dashboard**: `http://localhost:8501`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`
- **FastAPI Health**: `http://localhost:8000/health`
- **MLflow Tracking UI**: `http://localhost:5000`

Stop and clean containers:

```bash
docker compose down
```

### Option B: Local Development Setup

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

---

## 6. REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Service discovery metadata (`service`, `version`, `docs_url`, `health_url`) |
| `GET` | `/health` | Readiness probe reporting `model_loaded`, `model_alias`, `app_env`, and timestamp |
| `POST` | `/predict` | Scores 1 to 500 Arabica coffee samples, attaches `X-Request-ID`, logs to `audit.jsonl` |
| `POST` | `/train` | Runs full training & CV pipeline, updates `champion` alias, hot-reloads active model |
| `GET` | `/monitoring/drift` | Computes EvidentlyAI `DataDriftPreset` metrics from live audit logs vs. baseline |
| `GET` | `/monitoring/drift/html` | Returns standalone interactive EvidentlyAI HTML drift report |

### Example Requests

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

Standalone verification clients are provided in [`scripts/test_api.sh`](scripts/test_api.sh) and [`scripts/test_client.py`](scripts/test_client.py).

---

## 7. Quality Gates & CI/CD

Every change is gated locally via [`.pre-commit-config.yaml`](.pre-commit-config.yaml) and remotely on push/PR via [`.github/workflows/ci.yaml`](.github/workflows/ci.yaml):

1. **Code Quality & Security Gate**: `pre-commit` hygiene hooks, `gitleaks/gitleaks-action@v2`, `flake8` (max-line-length `120`, <= 1% error gate), and `pyright src` (gentle strict mode, 0 errors).
2. **Test Suite & 95% Coverage Gate**: `pytest --cov=src --cov=tests --cov-fail-under=95` (enforces >= 95% coverage across both source and test modules).
3. **Docker Container Build & Validation**: Validates `compose.yaml`, builds multi-stage image with Buildx, boots container, and actively polls `/health`.

### Local Verification Commands

```powershell
uv run pytest --cov=src --cov=tests --cov-report=term-missing --cov-fail-under=95
uv run flake8
uv run pyright src
uv run pre-commit run --all-files

# Validate deliverables and package Moodle upload ZIP in dist/
uv run python scripts/export_processed_dataset.py
uv run python scripts/package_moodle_submission.py
```

---

## 8. Repository Structure

```text
.
├── .github/workflows/ci.yaml        # 3-job automated CI pipeline
├── data/
│   ├── raw/
│   │   ├── dataset.csv              # Raw CQI Arabica dataset (DVC-tracked)
│   │   └── dataset.csv.dvc          # DVC MD5 pointer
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
│   ├── config.py                    # Pydantic typed Settings loaded from env/.env
│   ├── data/                        # loader.py, cleaner.py, schema.py
│   ├── features/                    # preprocessor.py (ColumnTransformer + DateFeatureExtractor)
│   ├── models/                      # baseline.py, evaluator.py, registry.py, trainer.py
│   ├── security/                    # integrity.py (SHA-256 / HMAC signing & safe_load_model)
│   ├── api/                         # app.py, schemas.py, dependencies.py, audit.py, routes/
│   └── monitoring/                  # drift.py (EvidentlyAI DataDriftPreset & pandas 3.x shim)
├── tests/
│   ├── unit/                        # Unit tests covering modules, scripts, and frontend helpers
│   ├── api/                         # FastAPI TestClient route tests
│   ├── security/                    # Artifact integrity & tampering tests
│   └── integration/                 # End-to-end API lifecycle & OWASP header tests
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

---

## 9. Design Trade-offs, Technical Debt & Limitations

- **Apache Airflow Omission (+5% optional extra)**: Airflow was deliberately excluded from `compose.yaml` to avoid multi-gigabyte memory overhead and scheduler instability on a single development workstation, prioritizing container startup reliability, Gentle Strict Pyright (`+5%`), and feature-branch Git history (`+4%`). Retraining automation remains accessible via `POST /train` with concurrency locking.
- **Imbalanced Minority Class Performance**: Only ~13.7% (`180/1,310`) of CQI records fall below 80.0 SCA points (`Commercial`). While `class_weight="balanced"` improves recall, pre-roast physical features alone have bounded predictive signal (`RandomForest` holdout Commercial F1 `0.4286`), so borderline lots should still undergo sensory cupping.
- **Network-Level Auth Boundary**: The FastAPI endpoints do not implement API-key or OAuth authentication natively; the stack assumes single-host local execution or private bridge networking (`coffee-network`) behind a TLS-terminating reverse proxy if exposed externally.
- **Audit Log Rotation & Drift Reference Reload**: Inference logs append to `data/audit/audit.jsonl` without automatic log rotation, and `DriftDetector` reloads the cleaned baseline from `data/raw/dataset.csv` per drift evaluation call.

---

## 10. Runtime Evidence & Screenshots

Execution screenshots of the live containerized stack are stored in [`docs/screenshots/`](docs/screenshots/):

| Component | Screenshot Path | Verification Focus |
| :--- | :--- | :--- |
| **MLflow Dashboard** | [`01_mlflow_dashboard.png`](docs/screenshots/01_mlflow_dashboard.png) | Experiment runs (`coffee-quality-evaluation`), logged CV/test metrics, and registered `coffee-quality-model` versions (`v1`, `v2`) |
| **REST API & Test Execution** | [`02_api_swagger_predict.png`](docs/screenshots/02_api_swagger_predict.png) | FastAPI Swagger UI (`POST /predict` HTTP `200`), prediction JSON, OWASP headers, and `X-Request-ID` |
| **Docker Containers** | [`03_docker_containers.png`](docs/screenshots/03_docker_containers.png) | `docker compose ps` showing `coffee-mlflow`, `coffee-api`, and `coffee-frontend` running as `healthy` |
| **Streamlit & EvidentlyAI** | [`04_streamlit_evidently_drift.png`](docs/screenshots/04_streamlit_evidently_drift.png) | Live service status, per-feature statistical tests, and embedded EvidentlyAI drift report |

### MLflow Tracking & Model Registry (`localhost:5000`)

![MLflow Dashboard](docs/screenshots/01_mlflow_dashboard.png)

### FastAPI REST API Inference Verification (`localhost:8000/docs`)

![FastAPI Swagger Predict Response](docs/screenshots/02_api_swagger_predict.png)

### Docker Compose Running Containers (`docker compose ps`)

![Docker Compose Containers](docs/screenshots/03_docker_containers.png)

### Streamlit & EvidentlyAI Drift Monitoring Dashboard (`localhost:8501`)

![Streamlit EvidentlyAI Drift Dashboard](docs/screenshots/04_streamlit_evidently_drift.png)

---

## 11. AI-Assisted Development Note

Per course guidelines, AI pair-programming assistance was used during development to scaffold boilerplate modules, draft repetitive unit tests, diagnose CI/Docker build edge cases (such as encoding, Windows/Linux dependency markers, and pandas compatibility), and review documentation structure. All system architecture choices, anti-leakage rules, security gates, local/container verification, and Git commits were reviewed and directed by the author.
