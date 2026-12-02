import io
import os
import joblib
import numpy as np
import pandas as pd
from azure.cosmos import CosmosClient
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel
from serving_api.rbac import (
    authenticate_user,
    create_access_token,
    require_role,
    seed_default_users,
)

load_dotenv(override=True)

app = FastAPI(title="StoreSales Medallion RBAC API")

# Seed default users (owner1 / owner123 and emp1 / emp123) on startup
seed_default_users()

# Cosmos DB & Azurite Blob Clients
cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,
)
db = cosmos_client.get_database_client(os.environ["COSMOS_DATABASE"])
silver_container = db.get_container_client("silver_sales")
gold_container = db.get_container_client(os.getenv("COSMOS_CONTAINER", "gold_demand_summary"))

blob_service = BlobServiceClient.from_connection_string(
    os.environ["AZURE_STORAGE_CONNECTION_STRING"]
)
weights_container = blob_service.get_container_client("model-weights")

MODEL_CACHE = {}


class LoginRequest(BaseModel):
    username: str
    password: str


class PredictionRequest(BaseModel):
    model_name: str = "lgbm"          # Choose which model weights to load from Blob
    family: str = "GROCERY I"
    store_nbr: int = 1
    store_type: str = "A"
    cluster: int = 5
    city: str = "Quito"
    onpromotion: int = 0
    dcoilwtico: float = 50.0
    transactions: int = 1500
    year: int = 2017
    month: int = 8
    day: int = 16
    dayofweek: int = 2
    is_weekend: int = 0
    is_holiday: int = 0
    sales_lag_7: float = 2000.0
    sales_lag_14: float = 1950.0
    rolling_mean_7: float = 2100.0
    rolling_mean_30: float = 2050.0


def load_model_weights(model_name: str, family: str):
    safe_fam = family.lower().replace(" ", "_").replace("/", "_").replace(",", "_")
    blob_name = f"{model_name.lower()}_{safe_fam}.joblib"

    if blob_name in MODEL_CACHE:
        return MODEL_CACHE[blob_name]

    blob_client = weights_container.get_blob_client(blob_name)
    if not blob_client.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model weights '{blob_name}' not found in Blob Storage.",
        )

    bundle = joblib.load(io.BytesIO(blob_client.download_blob().readall()))
    MODEL_CACHE[blob_name] = bundle
    return bundle


# --- Auth ---
@app.post("/auth/login")
def login(req: LoginRequest):
    user = authenticate_user(req.username, req.password)
    token = create_access_token(user["username"], user["role"])
    return {"access_token": token, "token_type": "bearer", "role": user["role"]}


# --- Model Weights & Prediction (Owner + Employee) ---
@app.get("/model/available")
def list_available_models(user: dict = Depends(require_role(["owner", "employee"]))):
    blobs = [b.name for b in weights_container.list_blobs()]
    return {"user": user["username"], "available_weights": blobs}


@app.post("/model/prediction")
def predict_sales(
    req: PredictionRequest,
    user: dict = Depends(require_role(["owner", "employee"])),
):
    bundle = load_model_weights(req.model_name, req.family)
    model = bundle["model"]
    features = bundle["features"]

    row = {
        "store_nbr": req.store_nbr,
        "store_type_code": bundle["store_type_map"].get(req.store_type, -1),
        "cluster": req.cluster,
        "city_code": bundle["city_map"].get(req.city, -1),
        "onpromotion": req.onpromotion,
        "dcoilwtico": req.dcoilwtico,
        "transactions": req.transactions,
        "year": req.year,
        "month": req.month,
        "day": req.day,
        "dayofweek": req.dayofweek,
        "is_weekend": req.is_weekend,
        "is_holiday": req.is_holiday,
        "is_new_year": 1 if (req.month == 1 and req.day == 1) else 0,
        "sales_lag_7": req.sales_lag_7,
        "sales_lag_14": req.sales_lag_14,
        "rolling_mean_7": req.rolling_mean_7,
        "rolling_mean_30": req.rolling_mean_30,
    }

    X = pd.DataFrame([row])[features]
    pred_sales = float(np.clip(np.expm1(model.predict(X))[0], 0, None))

    return {
        "requested_by": user["username"],
        "role": user["role"],
        "model_used": req.model_name,
        "family": req.family,
        "predicted_sales": round(pred_sales, 2),
    }


# --- Gold Layer (Owner ONLY) ---
@app.get("/gold")
def get_gold_layer(user: dict = Depends(require_role(["owner"]))):
    items = list(
        gold_container.query_items(
            query="SELECT * FROM c",
            enable_cross_partition_query=True,
        )
    )
    cleaned = [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
    return {"user": user["username"], "role": user["role"], "count": len(cleaned), "gold_data": cleaned}


# --- Silver Layer (Employee + Owner) ---
@app.get("/silver")
def get_silver_layer(
    family: str = Query("GROCERY I"),
    limit: int = Query(20, ge=1, le=200),
    user: dict = Depends(require_role(["employee", "owner"])),
):
    items = list(
        silver_container.query_items(
            query=f"SELECT TOP {limit} * FROM c WHERE c.family = @fam",
            parameters=[{"name": "@fam", "value": family}],
            partition_key=family,
        )
    )
    cleaned = [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]
    return {"user": user["username"], "role": user["role"], "family": family, "records": cleaned}

@app.post("/model/reload")
def reload_model_cache():
    MODEL_CACHE.clear()
    return {"status": "Model cache cleared. Next prediction will load fresh weights from Blob."}