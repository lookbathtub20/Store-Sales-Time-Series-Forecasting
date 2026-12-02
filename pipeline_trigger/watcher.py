import json
import os
import subprocess
import sys
import time
import urllib.request
from azure.storage.blob import BlobServiceClient
from dotenv import load_dotenv

load_dotenv(override=True)

RAW_CONTAINER = os.getenv("RAW_BLOB_CONTAINER", "raw-zone")
POLL_INTERVAL_SECONDS = 5
STATE_FILE = "pipeline_trigger/blob_state.json"
SERVING_RELOAD_URL = os.getenv("SERVING_RELOAD_URL", "http://127.0.0.1:8001/model/reload")

PIPELINE_STEPS = [
    ("Bronze ETL", "medallion_etl/blob_to_bronze.py"),
    ("Silver ETL", "medallion_etl/bronze_to_silver.py"),
    ("ML Training", "ml_pipeline/train_model.py"),
    ("Gold ETL", "medallion_etl/silver_to_gold.py"),
]

blob_service = BlobServiceClient.from_connection_string(
    os.environ["AZURE_STORAGE_CONNECTION_STRING"]
)
raw_container = blob_service.get_container_client(RAW_CONTAINER)
if not raw_container.exists():
    raw_container.create_container()


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state: dict):
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def get_current_blobs() -> dict:
    """Returns {blob_name: etag} for all blobs in the raw container."""
    return {b.name: str(b.etag) for b in raw_container.list_blobs()}


def notify_serving_api():
    """Clears the in-memory model cache in serving_api so new weights load immediately."""
    try:
        req = urllib.request.Request(SERVING_RELOAD_URL, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"[Pipeline] Serving API cache reloaded (HTTP {resp.status}).")
    except Exception as e:
        print(f"[Pipeline] Serving API not reachable for reload (skipping): {e}")


def run_pipeline(changed_files: list[str]):
    print(f"\n{'='*60}")
    print(f"[EVENT TRIGGER] New/updated blob(s) detected: {changed_files}")
    print(f"{'='*60}")

    for step_name, script_path in PIPELINE_STEPS:
        if not os.path.exists(script_path):
            print(f"[ERROR] Script not found: {script_path}. Aborting pipeline.")
            return False

        print(f"\n>>> Running {step_name} ({script_path})...")
        result = subprocess.run([sys.executable, script_path], check=False)

        if result.returncode != 0:
            print(f"[ERROR] {step_name} failed with exit code {result.returncode}. Stopping pipeline.")
            return False

        print(f">>> {step_name} completed successfully.")

    notify_serving_api()
    print(f"\n[SUCCESS] Full Medallion + ML pipeline finished!\n")
    return True


def main():
    print(f"Watching Azurite container '{RAW_CONTAINER}' every {POLL_INTERVAL_SECONDS}s...")

    # Initialize state with existing blobs on first run so it doesn't immediately re-run old files
    known_state = load_state()
    if not known_state:
        known_state = get_current_blobs()
        save_state(known_state)
        print(f"Initialized baseline with {len(known_state)} existing blob(s). Waiting for new uploads...")

    while True:
        try:
            current_state = get_current_blobs()
            changed_files = [
                name for name, etag in current_state.items()
                if known_state.get(name) != etag
            ]

            if changed_files:
                success = run_pipeline(changed_files)
                if success:
                    known_state = current_state
                    save_state(known_state)
        except Exception as e:
            print(f"[Watcher Error] {e}")

        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()