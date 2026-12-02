import io
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from azure.storage.blob import BlobServiceClient
from azure.cosmos import CosmosClient, PartitionKey
from dotenv import load_dotenv

load_dotenv()

# 1. Connect to Azurite (Blob) and Local Cosmos DB Emulator
blob_service = BlobServiceClient.from_connection_string(
    os.environ["AZURE_STORAGE_CONNECTION_STRING"]
)
blob_container = blob_service.get_container_client("raw-zone")

cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,  # Required for local Cosmos DB Emulator
)
db = cosmos_client.create_database_if_not_exists(id=os.environ["COSMOS_DATABASE"])
bronze_container = db.create_container_if_not_exists(
    id="bronze_sales",
    partition_key=PartitionKey(path="/family"),
)


def load_latest_csv(dataset_prefix: str) -> pd.DataFrame:
    """Finds and downloads the latest uploaded CSV for a given dataset prefix."""
    blobs = sorted(
        [b.name for b in blob_container.list_blobs(name_starts_with=f"{dataset_prefix}/")]
    )
    if not blobs:
        raise FileNotFoundError(f"No blob found under '{dataset_prefix}/' in raw-zone.")
    raw_bytes = blob_container.download_blob(blobs[-1]).readall()
    print(f"Loaded {blobs[-1]}")
    return pd.read_csv(io.BytesIO(raw_bytes))


# 2. Load raw datasets from Blob Storage
try:
    base_df = load_latest_csv("train")
    needed_base_cols = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]
except FileNotFoundError:
    print("train.csv not found in Blob. Falling back to test.csv...")
    base_df = load_latest_csv("test")
    needed_base_cols = ["id", "date", "store_nbr", "family", "onpromotion"]

stores_df = load_latest_csv("stores")
oil_df = load_latest_csv("oil")
transactions_df = load_latest_csv("transactions")
holidays_df = load_latest_csv("holidays_events")

# Set row limit (None for full dataset)
MAX_ROWS = 300000
if MAX_ROWS and len(base_df) > MAX_ROWS:
    base_df = base_df.tail(MAX_ROWS).copy()

# 3. Select only needed columns (NO CLEANING)
base_df = base_df[needed_base_cols]
stores_df = stores_df[["store_nbr", "city", "state", "type", "cluster"]].rename(
    columns={"type": "store_type"}
)
oil_df = oil_df[["date", "dcoilwtico"]]
transactions_df = transactions_df[["date", "store_nbr", "transactions"]]

holidays_df = (
    holidays_df[["date", "type", "locale", "transferred"]]
    .drop_duplicates(subset=["date"])
    .rename(columns={"type": "holiday_type"})
)

# 4. Perform Left Joins
bronze_df = (
    base_df.merge(stores_df, on="store_nbr", how="left")
    .merge(oil_df, on="date", how="left")
    .merge(transactions_df, on=["date", "store_nbr"], how="left")
    .merge(holidays_df, on="date", how="left")
)

print(f"Joined Bronze shape: {bronze_df.shape}")

# 5. Convert to JSON-safe records (cast to object first so NaN becomes Python None)
bronze_df["id"] = bronze_df["id"].astype(str)
records = bronze_df.astype(object).where(pd.notnull(bronze_df), None).to_dict("records")

# 6. Parallel Upsert to Cosmos DB (bronze_sales)
MAX_WORKERS = 20
total = len(records)
inserted = 0
failed = 0
start_time = time.time()


def upsert_doc(doc):
    bronze_container.upsert_item(doc)


print(f"Starting parallel upsert of {total} records with {MAX_WORKERS} workers...")

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [executor.submit(upsert_doc, doc) for doc in records]
    for future in as_completed(futures):
        try:
            future.result()
            inserted += 1
        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"Error upserting record: {e}")

        if (inserted + failed) % 10000 == 0:
            elapsed = time.time() - start_time
            print(f"Progress: {inserted + failed}/{total} ({elapsed:.1f}s elapsed)")

elapsed = time.time() - start_time
print(
    f"Done in {elapsed:.1f}s! Inserted: {inserted}, Failed: {failed} -> "
    f"{os.environ['COSMOS_DATABASE']}/bronze_sales"
)