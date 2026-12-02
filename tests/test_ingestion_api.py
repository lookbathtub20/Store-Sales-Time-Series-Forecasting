import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def ingestion(monkeypatch, load_module, azure_conn_str):
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", azure_conn_str)
    module = load_module("ingestion_main", "ingestion_api/main.py")
    module.container_client = MagicMock()  # endpoints read this global at call time
    module.container_client.exists.return_value = True
    return module


def test_upload_csv_stores_blob_under_dataset_and_date(ingestion):
    payload = b"id,sales\n1,10\n"
    with TestClient(ingestion.app) as client:
        resp = client.post(
            "/upload/train", files={"file": ("train.csv", payload, "text/csv")}
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "uploaded"
    assert body["dataset"] == "train"
    assert body["size_bytes"] == len(payload)
    assert re.fullmatch(r"train/\d{4}-\d{2}-\d{2}/train\.csv", body["blob_path"])
    ingestion.container_client.upload_blob.assert_called_once_with(
        name=body["blob_path"], data=payload, overwrite=True
    )


@pytest.mark.parametrize("filename", ["train.txt", "data.json", "train.csv.exe"])
def test_upload_rejects_non_csv(ingestion, filename):
    with TestClient(ingestion.app) as client:
        resp = client.post("/upload/train", files={"file": (filename, b"x", "text/plain")})

    assert resp.status_code == 400
    assert "Only .csv" in resp.json()["detail"]
    ingestion.container_client.upload_blob.assert_not_called()


def test_upload_without_file_is_422(ingestion):
    with TestClient(ingestion.app) as client:
        assert client.post("/upload/train").status_code == 422


def test_list_blobs_returns_names(ingestion):
    ingestion.container_client.list_blobs.return_value = [
        SimpleNamespace(name="train/2017-08-16/train.csv"),
        SimpleNamespace(name="oil/2017-08-16/oil.csv"),
    ]
    with TestClient(ingestion.app) as client:
        resp = client.get("/blobs")

    assert resp.status_code == 200
    assert resp.json() == {
        "blobs": ["train/2017-08-16/train.csv", "oil/2017-08-16/oil.csv"]
    }


def test_startup_creates_container_when_missing(ingestion):
    ingestion.container_client.exists.return_value = False
    with TestClient(ingestion.app):
        pass
    ingestion.container_client.create_container.assert_called_once()


def test_startup_skips_creation_when_container_exists(ingestion):
    with TestClient(ingestion.app):
        pass
    ingestion.container_client.create_container.assert_not_called()
