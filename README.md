# Store Sales Time Series Forecasting (Medallion + ML + RBAC)

End-to-end local data & ML pipeline using **Azurite** (Blob Storage), **Azure Cosmos DB Emulator**, **LightGBM**, and **FastAPI**.

## Architecture

```mermaid
flowchart TD
    %% 1. Ingestion
    CSV["Local CSV Files\ntrain/test, stores, oil, transactions, holidays_events"] -->|"POST /upload/{dataset_name}"| ING["ingestion_api/main.py\nFastAPI on :8000"]
    ING -->|"Upload {dataset}/{YYYY-MM-DD}/{file}.csv"| RAW["Azurite Blob Storage\nContainer: raw-zone"]

    %% 2. Event Trigger
    RAW -->|"Poll every 5s & compare ETags"| WATCH["pipeline_trigger/watcher.py\nState: blob_state.json"]

    %% 3. Medallion ETL + ML Pipeline
    WATCH -->|"Step 1"| BRONZE["medallion_etl/blob_to_bronze.py\nDownload latest CSVs, left-join, cap 300k rows"]
    RAW -.->|"load_latest_csv"| BRONZE
    BRONZE -->|"Parallel upsert"| C_BRONZE[("Cosmos DB\nbronze_sales")]

    WATCH -->|"Step 2"| SILVER["medallion_etl/bronze_to_silver.py\nCalendar features, ffill/bfill oil, holiday & numeric clean"]
    C_BRONZE -->|"Read by family partition"| SILVER
    SILVER -->|"Parallel upsert"| C_SILVER[("Cosmos DB\nsilver_sales")]

    WATCH -->|"Step 3"| TRAIN["ml_pipeline/train_model.py\nTop 5 families, lags/rolling means, LightGBM 70/10/20"]
    C_SILVER -->|"Query Top 5 families"| TRAIN
    TRAIN -->|"Upload lgbm_family.joblib"| WEIGHTS["Azurite Blob Storage\nContainer: model-weights"]
    TRAIN -->|"Write metrics"| METRICS["ml_pipeline/model_metrics.json"]

    WATCH -->|"Step 4"| GOLD["medallion_etl/silver_to_gold.py\nCompute family KPIs & merge model metrics"]
    C_SILVER -->|"Query per family"| GOLD
    METRICS -->|"Read metrics"| GOLD
    GOLD -->|"Upsert summary"| C_GOLD[("Cosmos DB\ngold_demand_summary")]

    %% 4. Serving & RBAC
    WATCH -->|"Step 5: POST /model/reload"| SERVE["serving_api/main.py + rbac.py\nFastAPI RBAC on :8001"]
    USERS[("Cosmos DB\nusers: owner1 / emp1")] <-->|"POST /auth/login (JWT HS256)"| SERVE
    WEIGHTS -->|"Download & cache .joblib"| SERVE
    C_SILVER -->|"GET /silver (employee + owner)"| SERVE
    C_GOLD -->|"GET /gold (owner only)"| SERVE
    SERVE -->|"GET /model/available & POST /model/prediction"| CLIENT["API Clients\n(employee / owner)"]

    %% 5. CI Quality Gates
    GIT["Git Push / PR\nmaster / main"] --> CI[".github/workflows/ci.yml\ncompileall -> ruff -> pytest (tests/test_smoke.py)"]
```

1. **Raw Ingestion (`ingestion_api/main.py`)** — FastAPI service (`:8000`) accepting `.csv` uploads (`POST /upload/{dataset_name}`) into the `raw-zone` Blob container and listing blobs (`GET /blobs`).
2. **Medallion ETL (`medallion_etl/`)**
   - `blob_to_bronze.py`: Loads raw CSVs (`train` or `test` fallback, `stores`, `oil`, `transactions`, `holidays_events`), performs left joins, and upserts into Cosmos DB `bronze_sales`.
   - `bronze_to_silver.py`: Cleans dates, oil prices, transactions, holidays, and numeric fields; upserts into `silver_sales`.
   - `silver_to_gold.py`: Computes per-family business analytics and combines them with `ml_pipeline/model_metrics.json` in `gold_demand_summary`.
3. **ML Training (`ml_pipeline/train_model.py`)** — Trains LightGBM models for the top 5 product families (`GROCERY I`, `BEVERAGES`, `PRODUCE`, `CLEANING`, `DAIRY`), uploads `.joblib` bundles to the `model-weights` Blob container, and writes `ml_pipeline/model_metrics.json`.
4. **Serving API (`serving_api/main.py`, `serving_api/rbac.py`)** — JWT RBAC FastAPI service (`:8001`) exposing `/auth/login`, `/model/available`, `/model/prediction`, `/model/reload`, `/silver` (`employee` & `owner`), and `/gold` (`owner` only).
5. **Event Watcher (`pipeline_trigger/watcher.py`)** — Polls `raw-zone` every 5 seconds and triggers `Bronze -> Silver -> ML Training -> Gold -> /model/reload` when new or updated blobs appear.

## Quickstart

### 1. Prerequisites & Environment
- Start **Azurite** (Blob endpoint `127.0.0.1:10000`) and **Azure Cosmos DB Emulator** (`localhost:8081`).
- Copy `.env.example` to `.env` and adjust values if needed:
  ```powershell
  Copy-Item .env.example .env
  ```
- Install dependencies:
  ```powershell
  pip install -r requirements.txt
  ```

### 2. Run the Services
```powershell
# Terminal 1: Raw Ingestion API (port 8000)
uvicorn ingestion_api.main:app --reload --port 8000

# Terminal 2: Gold Serving & Prediction API (port 8001)
uvicorn serving_api.main:app --reload --port 8001

# Terminal 3 (optional): Automated Blob Watcher
python pipeline_trigger/watcher.py
```

### 3. Run ETL & Training Manually
```powershell
python medallion_etl/blob_to_bronze.py
python medallion_etl/bronze_to_silver.py
python ml_pipeline/train_model.py
python medallion_etl/silver_to_gold.py
```

### 4. Default Seeded Users (Local Dev)
- **Owner**: `owner1` / `owner123` (full access including `GET /gold`)
- **Employee**: `emp1` / `emp123` (`GET /silver`, `GET /model/available`, `POST /model/prediction`)

## Running Tests & Checks
```powershell
pip install pytest httpx
python -m compileall ingestion_api medallion_etl ml_pipeline pipeline_trigger serving_api tests
pytest -v
```
