# MLSecOps Féléves Feladat - Rövid Összefoglaló

- **Név:** Tanácsi Roland
- **Neptun-kód:** `HCY41E`
- **Tárgy:** MLSecOps (`NKXML1HMLF`)
- **Dátum:** 2026.12.06
- **GitHub repository (nyílvános):** [https://github.com/tanacsiroland/mlsecops-coffee-quality-hcy41e](https://github.com/tanacsiroland/mlsecops-coffee-quality-hcy41e)

## 1. Screenshotok helye a Git repositoryban

A futtatást igazoló képernyőképek a **`docs/screenshots/`** könyvtárban találhatók:

- `docs/screenshots/01_mlflow_dashboard.png` — MLflow tracking futások (`coffee-quality-evaluation`) és Model Registry verziók (`coffee-quality-model` v1/v2).
- `docs/screenshots/02_api_swagger_predict.png` — FastAPI Swagger UI (`POST /predict` `200 OK` válasz, OWASP biztonsági fejlécek, `X-Request-ID`).
- `docs/screenshots/03_docker_containers.png` — `docker compose ps` kimenet a futó és `healthy` állapotú konténerekkel (`coffee-mlflow`, `coffee-api`, `coffee-frontend`).
- `docs/screenshots/04_streamlit_evidently_drift.png` — Streamlit webes felület az élő `API: Operational` állapottal és a beágyazott EvidentlyAI adatdrift-riporttal.

## 2. Megvalósítás és minőségkapuk összefoglalása

- **ML feladat és adatelőkészítés:** CQI Arabica kávé tételek bináris osztályozása (`Is_Specialty`: `1` ha a pontszám `>= 80.0`, egyébként `0`) kizárólag kóstolás előtti fizikai és termesztési jellemzőkből (`10` feature). A nyers adat DVC-vel verziózott (`data/raw/dataset.csv.dvc`), az előfeldolgozott tiszta halmaz (`1263` sor) a csomag mellékelt CSV fájlja.
- **Architektúra és üzemeltetés:** Egyetlen `docker compose up --build` paranccsal induló 3 konténeres stack (`MLflow :5000`, `FastAPI :8000`, `Streamlit :8501`), nem-root (`UID 10001`) futtatási környezettel, JSONL audit naplózással (`data/audit/audit.jsonl`) és SHA-256/HMAC modell-integritási ellenőrzéssel.
- **Automatizált ellenőrzések:** Git pre-commit hookok és 3 lépcsős GitHub Actions CI (`pytest` **99.27%** kódlefedettség, `flake8` 0 hiba `max-line-length=120` mellett, `pyright src` szelíd strict módban 0 hiba, `gitleaks` titokkeresés, Docker healthcheck).

## 3. Eltérések, hibaelhárítások és vállalt technikai adósság

- **Apache Airflow elhagyása:** A lokális fejlesztői munkaállomás memória-korlátai és a Compose stack megbízhatósága érdekében az opcionális Airflow szolgáltatás kimaradt; az automatizált újratanítás a konkurencia-védett (`HTTP 409` zárolású) `POST /train` API végponton és a Streamlit felületen érhető el.
- **Elhárított technikai problémák:**
  - *MLflow DNS-rebinding tiltás Compose hálózaton:* A belső `http://mlflow:5000` kéréseket az MLflow szerver kezdetben `403 Invalid Host header` hibával elutasította. A biztonsági middleware kikapcsolása helyett explicit `--allowed-hosts` fehérlistával (`localhost`, `127.0.0.1`, `mlflow`, `coffee-mlflow`) került javításra a `compose.yaml`-ban.
  - *CI és konténer-kompatibilitás:* A Windows-os `requirements.txt` UTF-16 BOM kódolása UTF-8-ra lett cserélve, a `pywin32` csomag `sys_platform == 'win32'` környezeti feltételt kapott, a LightGBM futásidejű függősége (`libgomp1`) bekerült a `Dockerfile`-ba, az EvidentlyAI pedig pandas 3.x kompatibilitási shim-et kapott.
- **Vállalt technikai adósság és korlátok:**
  - *Osztályegyensúlyhiány (~6:1):* A kevésbé reprezentált `Commercial` osztály (`14.2%`) előrejelzési F1-értéke (`~0.43`) a fizikai adatok információs korlátai miatt mérsékelt; határeseteknél érzékszervi ellenőrzés javasolt.
  - *API hitelesítés és log rotáció:* A FastAPI végpontok belső hálózatra vagy külső TLS/auth proxy mögé tervezettek (nincs beépített API-kulcs/OAuth), a `data/audit/audit.jsonl` pedig nem rotálódik automatikusan.
- **MI-használat:** A fejlesztés során MI "pair-programming" eszköz támogatásával történt a modulvázak és egységtesztek kialakítása, a CI/Docker hibák diagnosztizálása, valamint a dokumentáció rendszerezése; minden tervezési döntés, adat-szivárgás elleni kontroll, futtatási ellenőrzés és Git commit saját felülvizsgálattal valósult meg.
