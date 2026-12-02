import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from azure.cosmos import CosmosClient, PartitionKey
from dotenv import load_dotenv

load_dotenv()

# 1. Connect to Local Cosmos DB Emulator
cosmos_client = CosmosClient(
    os.environ["COSMOS_ENDPOINT"],
    os.environ["COSMOS_KEY"],
    connection_verify=False,
)
db = cosmos_client.get_database_client(os.environ["COSMOS_DATABASE"])
bronze_container = db.get_container_client("bronze_sales")
silver_container = db.create_container_if_not_exists(
    id="silver_sales",
    partition_key=PartitionKey(path="/family"),
)

# 2. Read records from Bronze ONE PARTITION (family) at a time to avoid emulator timeout
print("Reading from bronze_sales by partition (family)...")

FAMILIES = [
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BEVERAGES", "BOOKS", "BREAD/BAKERY",
    "CELEBRATION", "CLEANING", "DAIRY", "DELI", "EGGS", "FROZEN FOODS",
    "GROCERY I", "GROCERY II", "HARDWARE", "HOME AND KITCHEN I", "HOME AND KITCHEN II",
    "HOME APPLIANCES", "HOME CARE", "LADIESWEAR", "LAWN AND GARDEN", "LINGERIE",
    "LIQUOR,WINE,BEER", "MAGAZINES", "MEATS", "PERSONAL CARE", "PET SUPPLIES",
    "PLAYERS AND ELECTRONICS", "POULTRY", "PREPARED FOODS", "PRODUCE",
    "SCHOOL AND OFFICE SUPPLIES", "SEAFOOD",
]

items = []
for fam in FAMILIES:
    query = "SELECT * FROM c WHERE c.family = @fam"
    fam_items = list(
        bronze_container.query_items(
            query=query,
            parameters=[{"name": "@fam", "value": fam}],
            partition_key=fam,
            max_item_count=1000,
        )
    )
    items.extend(fam_items)
    if fam_items:
        print(f"  Fetched {len(fam_items)} rows for {fam} (Total: {len(items)})")

if not items:
    raise ValueError("bronze_sales is empty. Run blob_to_bronze.py first.")

df = pd.DataFrame(items)

# Drop Cosmos DB internal system fields (_rid, _self, _etag, _attachments, _ts)
sys_cols = [c for c in df.columns if c.startswith("_")]
df.drop(columns=sys_cols, inplace=True)
print(f"Loaded {len(df)} total rows from bronze_sales.")

# 3. Clean & Transform Columns
# A. Date parsing & calendar features
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["dayofweek"] = df["date"].dt.dayofweek
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

# B. Oil price: forward-fill then backward-fill nulls across sorted dates
df["dcoilwtico"] = pd.to_numeric(df["dcoilwtico"], errors="coerce").ffill().bfill()

# C. Transactions: fill missing store-day footfall with 0
df["transactions"] = pd.to_numeric(df["transactions"], errors="coerce").fillna(0).astype(int)

# D. Holidays: ignore transferred holidays & Work Days
df["transferred"] = df["transferred"].fillna(False).astype(bool)
df["holiday_type"] = df["holiday_type"].fillna("None")
df["locale"] = df["locale"].fillna("None")

df["is_holiday"] = (
    (df["holiday_type"] != "None")
    & (df["holiday_type"] != "Work Day")
    & (~df["transferred"])
).astype(int)

# E. Numeric safety for target & promotion
df["onpromotion"] = pd.to_numeric(df["onpromotion"], errors="coerce").fillna(0).astype(int)
if "sales" in df.columns:
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce").fillna(0.0).clip(lower=0.0)

# Convert date back to ISO string & ensure string id
df["date"] = df["date"].dt.strftime("%Y-%m-%d")
df["id"] = df["id"].astype(str)

# 4. Parallel Upsert to Cosmos DB (silver_sales)
records = df.astype(object).where(pd.notnull(df), None).to_dict("records")

MAX_WORKERS = 20
total = len(records)
inserted = 0
failed = 0
start_time = time.time()


def upsert_doc(doc):
    silver_container.upsert_item(doc)


print(f"Starting parallel upsert of {total} clean records into silver_sales...")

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

        if (inserted + failed) % 5000 == 0:
            elapsed = time.time() - start_time
            print(f"Progress: {inserted + failed}/{total} ({elapsed:.1f}s elapsed)")

elapsed = time.time() - start_time
print(
    f"Done in {elapsed:.1f}s! Inserted: {inserted}, Failed: {failed} -> "
    f"{os.environ['COSMOS_DATABASE']}/silver_sales"
)