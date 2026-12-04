import asyncio
import hashlib
import os
from azure.core.exceptions import ResourceExistsError, ResourceNotFoundError
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

load_dotenv(override=True)

app = FastAPI(title="StoreSales Idempotent Ingestion API")

RAW_CONTAINER = os.getenv("RAW_BLOB_CONTAINER", "raw-zone")

blob_service = BlobServiceClient.from_connection_string(
    os.environ["AZURE_STORAGE_CONNECTION_STRING"]
)
raw_container = blob_service.get_container_client(RAW_CONTAINER)
if not raw_container.exists():
    raw_container.create_container()


@app.post("/upload")
async def upload_csv(
    file: UploadFile = File(...),
    simulate_delay: int = Query(0, ge=0, le=30, description="Optional delay (seconds) to test concurrent lock"),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are allowed.")

    lock_client = raw_container.get_blob_client(f"_locks/{file.filename}.lock")

    # 1. Acquire atomic in-flight lock for this filename
    try:
        lock_client.upload_blob(data=b"LOCKED", overwrite=False)
    except ResourceExistsError:
        raise HTTPException(
            status_code=409,
            detail=f"Upload already in progress for '{file.filename}'. Try again after it completes.",
        )

    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        # Optional delay so you can visibly test two overlapping uploads
        if simulate_delay > 0:
            await asyncio.sleep(simulate_delay)

        file_hash = hashlib.sha256(content).hexdigest()
        csv_client = raw_container.get_blob_client(file.filename)

        # 2. Check if identical content is already stored (allows updated versions, blocks exact duplicates)
        try:
            props = csv_client.get_blob_properties()
            existing_hash = (props.metadata or {}).get("sha256")
            if existing_hash == file_hash:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "message": f"Identical '{file.filename}' already exists (no changes detected).",
                        "sha256": file_hash,
                    },
                )
        except ResourceNotFoundError:
            pass  # First time this filename is being uploaded

        # 3. Upload / overwrite with new version
        csv_client.upload_blob(
            data=content,
            overwrite=True,
            metadata={"sha256": file_hash},
        )

        return {
            "status": "uploaded",
            "filename": file.filename,
            "sha256": file_hash,
            "size_bytes": len(content),
        }
    finally:
        # 4. Always release the in-flight lock once finished (success or error)
        try:
            lock_client.delete_blob()
        except ResourceNotFoundError:
            pass