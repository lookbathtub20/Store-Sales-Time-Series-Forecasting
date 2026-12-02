import os
from datetime import datetime, timezone
from fastapi import FastAPI, UploadFile, File, HTTPException
from azure.storage.blob import BlobServiceClient

app = FastAPI(title="Raw Ingestion API")

conn_str = os.environ["AZURE_STORAGE_CONNECTION_STRING"]
blob_service = BlobServiceClient.from_connection_string(conn_str)
container_client = blob_service.get_container_client("raw-zone")

@app.on_event("startup")
def ensure_container():
    if not container_client.exists():
        container_client.create_container()

@app.post("/upload/{dataset_name}")
async def upload_raw_file(dataset_name: str, file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are allowed.")

    date_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    blob_path = f"{dataset_name}/{date_prefix}/{file.filename}"

    content = await file.read()
    container_client.upload_blob(name=blob_path, data=content, overwrite=True)

    return {
        "status": "uploaded",
        "dataset": dataset_name,
        "blob_path": blob_path,
        "size_bytes": len(content),
    }

@app.get("/blobs")
def list_blobs():
    return {"blobs": [b.name for b in container_client.list_blobs()]}