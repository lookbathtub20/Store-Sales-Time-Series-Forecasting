import io
import json
import os
from datetime import datetime, timezone
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from azure.cosmos import CosmosClient
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

load_dotenv()

TOP_5_FAMILIES = [
    "GROCERY I",
    "BEVERAGES",
    "PRODUCE",
    "CLEANING",
    "DAIRY",
]

FEATURES = [
    "store_nbr", "store_type_code", "cluster", "city_code",
    "onpromotion", "dcoilwtico", "transactions",
    "year", "month", "day", "dayofweek", "is_weekend", "is_holiday", "is_new_year",
    "sales_lag_7", "sales_lag_14", "rolling_mean_7", "rolling_mean_30",
]

# 1. Connect to Cosmos DB (Silver) & Azurite (Blob for Model Weights)
cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,
)
db = cosmos_client.get_database_client(os.environ["COSMOS_DATABASE"])
silver_container = db.get_container_client("silver_sales")

blob_service = BlobServiceClient.from_connection_string(
    os.environ["AZURE_STORAGE_CONNECTION_STRING"]
)
weights_container = blob_service.get_container_client("model-weights")
if not weights_container.exists():
    weights_container.create_container()


def rmsle(y_true, y_pred):
    y_pred_clipped = np.clip(y_pred, 0, None)
    return float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred_clipped))))


# 2. Read Silver Data for Top 5 Families (Partition-by-Partition)
print("Reading Top 5 families from silver_sales...")
all_items = []
for fam in TOP_5_FAMILIES:
    fam_items = list(
        silver_container.query_items(
            query="SELECT * FROM c WHERE c.family = @fam",
            parameters=[{"name": "@fam", "value": fam}],
            partition_key=fam,
            max_item_count=1000,
        )
    )
    all_items.extend(fam_items)
    print(f"  Fetched {len(fam_items)} rows for {fam}")

if not all_items:
    raise ValueError("No data found in silver_sales for Top 5 families. Run bronze_to_silver.py first.")

df = pd.DataFrame(all_items)
df["date"] = pd.to_datetime(df["date"])

# 3. Feature Engineering (EDA-driven)
df["is_new_year"] = ((df["month"] == 1) & (df["day"] == 1)).astype(int)

store_type_cats = sorted(df["store_type"].dropna().astype(str).unique().tolist())
city_cats = sorted(df["city"].dropna().astype(str).unique().tolist())

store_type_map = {v: i for i, v in enumerate(store_type_cats)}
city_map = {v: i for i, v in enumerate(city_cats)}

df["store_type_code"] = df["store_type"].astype(str).map(store_type_map).fillna(-1).astype(int)
df["city_code"] = df["city"].astype(str).map(city_map).fillna(-1).astype(int)

# 4. Train LightGBM per Family (70% Train / 10% Val / 20% Test Chronological Split)
results = []
trained_at = datetime.now(timezone.utc).isoformat()

for fam in TOP_5_FAMILIES:
    fam_df = df[df["family"] == fam].sort_values(["store_nbr", "date"]).reset_index(drop=True)
    if fam_df.empty:
        print(f"Skipping {fam}: no rows found.")
        continue

    # Lag & Rolling features per store (shifted to prevent leakage)
    grp = fam_df.groupby("store_nbr")["sales"]
    fam_df["sales_lag_7"] = grp.shift(7)
    fam_df["sales_lag_14"] = grp.shift(14)
    fam_df["rolling_mean_7"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    fam_df["rolling_mean_30"] = grp.transform(lambda s: s.shift(1).rolling(30, min_periods=1).mean())

    for col in ["sales_lag_7", "sales_lag_14", "rolling_mean_7", "rolling_mean_30"]:
        fam_df[col] = fam_df[col].fillna(0.0)

    # Global chronological sort for 70/10/20 split
    fam_df = fam_df.sort_values("date").reset_index(drop=True)
    n = len(fam_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.80)

    train_df = fam_df.iloc[:train_end]
    val_df = fam_df.iloc[train_end:val_end]
    test_df = fam_df.iloc[val_end:]

    X_train, y_train_log = train_df[FEATURES], np.log1p(train_df["sales"].values)
    X_val, y_val_raw = val_df[FEATURES], val_df["sales"].values
    y_val_log = np.log1p(y_val_raw)
    X_test, y_test_raw = test_df[FEATURES], test_df["sales"].values

    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        random_state=42,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_val, y_val_log)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    # Inverse-transform predictions from log1p back to actual sales scale
    val_preds = np.clip(np.expm1(model.predict(X_val)), 0, None)
    test_preds = np.clip(np.expm1(model.predict(X_test)), 0, None)

    val_mae = float(mean_absolute_error(y_val_raw, val_preds))
    val_rmse = float(np.sqrt(mean_squared_error(y_val_raw, val_preds)))
    val_rmsle = rmsle(y_val_raw, val_preds)

    test_rmse = float(np.sqrt(mean_squared_error(y_test_raw, test_preds)))
    test_mae = float(mean_absolute_error(y_test_raw, test_preds))
    test_rmsle = rmsle(y_test_raw, test_preds)
    test_r2 = float(r2_score(y_test_raw, test_preds))

    # Upload Model Bundle (model + encoders + feature order) to Azurite Blob Storage
    safe_fam_name = fam.lower().replace(" ", "_").replace("/", "_").replace(",", "_")
    blob_name = f"lgbm_{safe_fam_name}.joblib"

    bundle = {
        "model": model,
        "features": FEATURES,
        "store_type_map": store_type_map,
        "city_map": city_map,
        "family": fam,
    }
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    buffer.seek(0)
    weights_container.upload_blob(name=blob_name, data=buffer.read(), overwrite=True)

    record = {
        "id": f"lgbm_{safe_fam_name}",
        "family": fam,
        "model_name": "LightGBM",
        "weights_blob_path": f"model-weights/{blob_name}",
        "total_rows": int(n),
        "nonzero_rows": int((fam_df["sales"] > 0).sum()),
        "split_counts": {
            "train_70": int(len(train_df)),
            "val_10": int(len(val_df)),
            "test_20": int(len(test_df)),
        },
        "validation_loss": {
            "val_mae": round(val_mae, 4),
            "val_rmse": round(val_rmse, 4),
            "val_rmsle": round(val_rmsle, 4),
        },
        "test_metrics": {
            "rmse": round(test_rmse, 4),
            "mae": round(test_mae, 4),
            "rmsle": round(test_rmsle, 4),
            "r2_score": round(test_r2, 4),
        },
        "trained_at": trained_at,
    }
    results.append(record)
    print(
        f"[{fam}] Val MAE: {val_mae:.2f} | Val RMSE: {val_rmse:.2f} | "
        f"Val RMSLE: {val_rmsle:.4f} | Test R2: {test_r2:.4f} | Weights -> {blob_name}"
    )

# 5. Save Metrics JSON for silver_to_gold.py
os.makedirs("ml_pipeline", exist_ok=True)
output_path = "ml_pipeline/model_metrics.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print(f"\nTraining complete! Saved {len(results)} family metrics to {output_path}.")