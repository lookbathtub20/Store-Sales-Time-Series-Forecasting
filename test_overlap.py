import time
from concurrent.futures import ThreadPoolExecutor
import requests

FILE_PATH = "store-sales-time-series-forecasting/oil.csv"


def upload(label, delay=0):
    with open(FILE_PATH, "rb") as f:
        resp = requests.post(
            f"http://127.0.0.1:8000/upload?simulate_delay={delay}",
            files={"file": ("oil.csv", f, "text/csv")},
        )
    print(f"[{label}] HTTP {resp.status_code} -> {resp.json()}")


with ThreadPoolExecutor(max_workers=2) as ex:
    # Request 1 starts uploading and takes 5 seconds
    f1 = ex.submit(upload, "Upload 1 (in progress)", 5)
    time.sleep(1)  # Wait 1s so Upload 1 definitely holds the lock
    # Request 2 tries to upload oil.csv while Request 1 is still running
    f2 = ex.submit(upload, "Upload 2 (concurrent)", 0)

    f1.result()
    f2.result()