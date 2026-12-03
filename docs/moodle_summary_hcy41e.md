# MLSecOps féléves feladat összefoglaló

- Név: Tanácsi Roland
- Neptun-kód: `HCY41E`
- Tárgy: MLSecOps (`NKXML1HMLF`)
- Dátum: 2026.12.06.
- GitHub repository (nyilvános): [https://github.com/tanacsiroland/mlsecops-coffee-quality-hcy41e](https://github.com/tanacsiroland/mlsecops-coffee-quality-hcy41e)

## 1. Screenshotok helye a Git repositoryban

A futtatást igazoló képernyőképek a `docs/screenshots/` mappában vannak:

- `docs/screenshots/01_mlflow_dashboard.png`: MLflow futások (`coffee-quality-evaluation`) és regisztrált `coffee-quality-model` v1/v2 modellek.
- `docs/screenshots/02_api_swagger_predict.png`: FastAPI Swagger UI `POST /predict` 200-as válasz, OWASP fejlécekkel és `X-Request-ID`-vel.
- `docs/screenshots/03_docker_containers.png`: `docker compose ps` kimenet a három futó, `healthy` konténerrel (`coffee-mlflow`, `coffee-api`, `coffee-frontend`).
- `docs/screenshots/04_streamlit_evidently_drift.png`: Streamlit felület `API: Operational` állapottal és az alatta megjelenő EvidentlyAI drift-riporttal.

## 2. Rendszer és automatikus ellenőrzések

A modell a CQI Arabica adathalmazon bináris osztályozást végez (`Is_Specialty`: 1 ha a pontszám >= 80.0, különben 0) tíz kóstolás előtti fizikai és termesztési jellemző alapján. Az érzékszervi részpontszámokat az adatszivárgás elkerülésére eltávolítottam. A nyers adat DVC-vel verziózott (`data/raw/dataset.csv.dvc`), a megtisztított 1263 soros CSV pedig mellékelve van a feltöltött csomagban.

A rendszer egy `docker compose up --build` paranccsal indul három konténerben (`MLflow :5000`, `FastAPI :8000`, `Streamlit :8501`). A runtime konténer nem-root felhasználóval (`UID 10001`) fut, a kéréseket JSONL audit napló rögzíti (`data/audit/audit.jsonl`), a modellfájloknál pedig SHA-256 / HMAC ellenőrzés fut deserializáció előtt.

A repóban pre-commit hookok és háromlépcsős GitHub Actions CI fut: a `pytest` tesztkészlet 99.30%-os lefedettséggel zöld, a `flake8` (`max-line-length=120`) és a `pyright src` (szelíd strict mód) 0 hibát ad, lefut a `gitleaks` titokkeresés, és a Docker build plusz `/health` ellenőrzés is automatizált.

## 3. Eltérések, javított hibák és korlátok

Az opcionális Apache Airflow szolgáltatást kihagytam a `compose.yaml`-ból, mert a több extra konténer nagy memóriaigénye rontotta volna a helyi futtatás stabilitását. Az újratanítás a konkurens kéréseket `HTTP 409`-cel kizáró `POST /train` végponton és a Streamlit felületen indítható.

Két környezeti hibát kellett megoldanom a fejlesztés alatt:

- MLflow DNS-rebinding tiltás Compose hálózaton: a belső `http://mlflow:5000` kéréseket a szerver `403 Invalid Host header` hibával elutasította. A `compose.yaml`-ban felvettem egy `--allowed-hosts` fehérlistát (`localhost`, `127.0.0.1`, `mlflow`, `coffee-mlflow`), így a védelem aktív maradt.
- CI és konténer-kompatibilitás: a Windowsról mentett `requirements.txt` UTF-16 BOM kódolását UTF-8-ra konvertáltam, a `pywin32` kapott egy `sys_platform == 'win32'` feltételt, a `Dockerfile`-ba bekerült a LightGBM-hez kellő `libgomp1` csomag, az EvidentlyAI pedig kapott egy pandas 3.x kompatibilitási javítást.

Ismert korlátok:

- Az adathalmaz nagyjából 6:1 arányban kiegyensúlyozatlan (`Commercial` arány 14.2%), ezért a kisebbségi osztály F1-értéke csak ~0.43 körül alakul a pörkölés előtti adatokból.
- A FastAPI végpontokon nincs API-kulcsos vagy OAuth hitelesítés; helyi használatra vagy reverse proxy mögötti belső hálózatra készültek.
- A `data/audit/audit.jsonl` naplóhoz nincs beépített log-rotáció.

A fejlesztés során használtam MI kódolási asszisztens támogatást a modulvázak, a tesztek, a CI/Docker hibakeresés és a dokumentáció írása közben; a rendszer felépítését, az adatszivárgás kizárását és a futtatási ellenőrzéseket végig én irányítottam és commitoltam.
