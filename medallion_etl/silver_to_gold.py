import json
import os
from datetime import datetime, timezone
import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey
from dotenv import load_dotenv

load_dotenv()

METRICS_FILE = "ml_pipeline/model_metrics.json"
GOLD_CONTAINER_NAME = os.getenv("COSMOS_CONTAINER", "gold_demand_summary")

if not os.path.exists(METRICS_FILE):
    raise FileNotFoundError(
        f"{METRICS_FILE} not found. Run 'python ml_pipeline/train_model.py' first."
    )

with open(METRICS_FILE, "r", encoding="utf-8") as f:
    metrics_records = json.load(f)

cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,
)
db = cosmos_client.get_database_client(os.environ["COSMOS_DATABASE"])
silver_container = db.get_container_client("silver_sales")
gold_container = db.create_container_if_not_exists(
    id=GOLD_CONTAINER_NAME,
    partition_key=PartitionKey(path="/family"),
)


def compute_family_analytics(fam: str) -> dict:
    items = list(
        silver_container.query_items(
            query="SELECT * FROM c WHERE c.family = @fam",
            parameters=[{"name": "@fam", "value": fam}],
            partition_key=fam,
            max_item_count=1000,
        )
    )
    if not items:
        return {}

    df = pd.DataFrame(items)
    sales = pd.to_numeric(df["sales"], errors="coerce").fillna(0.0)

    top_store = int(df.groupby("store_nbr")["sales"].sum().idxmax())
    top_city = str(df.groupby("city")["sales"].sum().idxmax())

    weekend_avg = float(df.loc[df["is_weekend"] == 1, "sales"].mean() or 0.0)
    weekday_avg = float(df.loc[df["is_weekend"] == 0, "sales"].mean() or 0.0)
    holiday_avg = float(df.loc[df["is_holiday"] == 1, "sales"].mean() or 0.0)

    return {
        "total_records": int(len(df)),
        "date_range": {
            "start": str(df["date"].min()),
            "end": str(df["date"].max()),
        },
        "total_sales": round(float(sales.sum()), 2),
        "avg_sales": round(float(sales.mean()), 2),
        "median_sales": round(float(sales.median()), 2),
        "max_sales": round(float(sales.max()), 2),
        "zero_sales_pct": round(float((sales == 0).mean() * 100), 2),
        "total_promotions": int(pd.to_numeric(df["onpromotion"], errors="coerce").fillna(0).sum()),
        "top_performing_store": top_store,
        "top_performing_city": top_city,
        "weekend_avg_sales": round(weekend_avg, 2),
        "weekday_avg_sales": round(weekday_avg, 2),
        "holiday_avg_sales": round(holiday_avg, 2),
    }


pushed_at = datetime.now(timezone.utc).isoformat()

for doc in metrics_records:
    fam = doc["family"]
    print(f"Computing business analytics for {fam}...")

    gold_doc = {
        "id": doc["id"],
        "family": fam,
        "model_name": doc["model_name"],
        "weights_blob_path": doc["weights_blob_path"],
        "analytics": compute_family_analytics(fam),
        "split_counts": doc["split_counts"],
        "validation_loss": doc["validation_loss"],
        "test_metrics": doc["test_metrics"],
        "trained_at": doc["trained_at"],
        "gold_updated_at": pushed_at,
    }

    gold_container.upsert_item(gold_doc)
    print(
        f"Upserted Gold -> {fam} | "
        f"Total Sales: {gold_doc['analytics'].get('total_sales', 0):,.2f} | "
        f"Val RMSE: {doc['validation_loss']['val_rmse']} | "
        f"Test MAE: {doc['test_metrics']['mae']}"
    )

print(
    f"\nDone! {len(metrics_records)} Gold documents inserted into "
    f"{os.environ['COSMOS_DATABASE']}/{GOLD_CONTAINER_NAME}"
)