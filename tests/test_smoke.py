import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _set_test_env() -> None:
    os.environ["AZURE_STORAGE_CONNECTION_STRING"] = (
        "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;"
        "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
        "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
    )
    os.environ["COSMOS_ENDPOINT"] = "http://localhost:8081"
    os.environ["COSMOS_KEY"] = "test-cosmos-key"
    os.environ["COSMOS_DATABASE"] = "store_sales_medallion"
    os.environ["COSMOS_CONTAINER"] = "gold_demand_summary"
    os.environ["COSMOS_USERS_CONTAINER"] = "users"
    os.environ["JWT_SECRET"] = "test-jwt-secret-key-at-least-32-bytes-long"


@pytest.fixture()
def ingestion_client():
    _set_test_env()
    mock_container = MagicMock()
    mock_container.exists.return_value = True
    mock_container.list_blobs.return_value = [
        SimpleNamespace(name="stores/2026-12-02/stores.csv")
    ]

    mock_blob_service = MagicMock()
    mock_blob_service.get_container_client.return_value = mock_container

    sys.modules.pop("ingestion_api.main", None)
    with patch(
        "azure.storage.blob.BlobServiceClient.from_connection_string",
        return_value=mock_blob_service,
    ):
        module = importlib.import_module("ingestion_api.main")
        with TestClient(module.app) as client:
            yield client, mock_container
    sys.modules.pop("ingestion_api.main", None)


@pytest.fixture()
def serving_client():
    _set_test_env()
    mock_users_container = MagicMock()
    mock_silver_container = MagicMock()
    mock_gold_container = MagicMock()

    def _get_container_client(name: str):
        if name == "silver_sales":
            return mock_silver_container
        if name == "gold_demand_summary":
            return mock_gold_container
        return MagicMock()

    mock_db = MagicMock()
    mock_db.get_container_client.side_effect = _get_container_client
    mock_db.create_container_if_not_exists.return_value = mock_users_container

    mock_cosmos = MagicMock()
    mock_cosmos.create_database_if_not_exists.return_value = mock_db
    mock_cosmos.get_database_client.return_value = mock_db

    mock_weights_container = MagicMock()
    mock_weights_container.list_blobs.return_value = [
        SimpleNamespace(name="lgbm_grocery_i.joblib")
    ]
    mock_blob_service = MagicMock()
    mock_blob_service.get_container_client.return_value = mock_weights_container

    for mod in ("serving_api.main", "serving_api.rbac"):
        sys.modules.pop(mod, None)

    with (
        patch("azure.cosmos.CosmosClient", return_value=mock_cosmos),
        patch(
            "azure.storage.blob.BlobServiceClient.from_connection_string",
            return_value=mock_blob_service,
        ),
    ):
        rbac_mod = importlib.import_module("serving_api.rbac")
        main_mod = importlib.import_module("serving_api.main")
        yield {
            "client": TestClient(main_mod.app),
            "rbac": rbac_mod,
            "main": main_mod,
            "users_container": mock_users_container,
            "silver_container": mock_silver_container,
            "gold_container": mock_gold_container,
            "weights_container": mock_weights_container,
        }

    for mod in ("serving_api.main", "serving_api.rbac"):
        sys.modules.pop(mod, None)


def test_model_metrics_json_schema():
    metrics_path = REPO_ROOT / "ml_pipeline" / "model_metrics.json"
    assert metrics_path.exists()
    records = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert isinstance(records, list)
    assert len(records) == 5
    required_keys = {
        "id",
        "family",
        "model_name",
        "weights_blob_path",
        "split_counts",
        "validation_loss",
        "test_metrics",
    }
    for record in records:
        assert required_keys.issubset(record.keys())


def test_ingestion_upload_csv_and_reject_non_csv(ingestion_client):
    client, mock_container = ingestion_client

    ok_resp = client.post(
        "/upload/stores",
        files={"file": ("stores.csv", b"store_nbr,city\n1,Quito\n", "text/csv")},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["status"] == "uploaded"
    assert body["dataset"] == "stores"
    assert body["size_bytes"] > 0
    mock_container.upload_blob.assert_called_once()

    bad_resp = client.post(
        "/upload/stores",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_resp.status_code == 400


def test_ingestion_list_blobs(ingestion_client):
    client, _ = ingestion_client
    resp = client.get("/blobs")
    assert resp.status_code == 200
    assert resp.json() == {"blobs": ["stores/2026-12-02/stores.csv"]}


def test_serving_rbac_gold_and_silver(serving_client):
    client = serving_client["client"]
    rbac = serving_client["rbac"]
    serving_client["gold_container"].query_items.return_value = [
        {"id": "lgbm_grocery_i", "family": "GROCERY I", "_rid": "internal"}
    ]
    serving_client["silver_container"].query_items.return_value = [
        {"id": "1", "family": "GROCERY I", "sales": 120.5, "_etag": "etag"}
    ]

    emp_token = rbac.create_access_token("emp1", "employee")
    owner_token = rbac.create_access_token("owner1", "owner")

    # Employee can read silver, cannot read gold
    silver_resp = client.get(
        "/silver?family=GROCERY%20I&limit=5",
        headers={"Authorization": f"Bearer {emp_token}"},
    )
    assert silver_resp.status_code == 200
    assert silver_resp.json()["records"] == [
        {"id": "1", "family": "GROCERY I", "sales": 120.5}
    ]

    forbidden_resp = client.get(
        "/gold",
        headers={"Authorization": f"Bearer {emp_token}"},
    )
    assert forbidden_resp.status_code == 403

    # Owner can read gold and internal '_' fields are stripped
    gold_resp = client.get(
        "/gold",
        headers={"Authorization": f"Bearer {owner_token}"},
    )
    assert gold_resp.status_code == 200
    assert gold_resp.json()["count"] == 1
    assert gold_resp.json()["gold_data"] == [
        {"id": "lgbm_grocery_i", "family": "GROCERY I"}
    ]


def test_serving_login_and_model_endpoints(serving_client):
    client = serving_client["client"]
    rbac = serving_client["rbac"]
    serving_client["users_container"].query_items.return_value = [
        {
            "id": "owner1",
            "username": "owner1",
            "password_hash": rbac.hash_password("owner123"),
            "role": "owner",
        }
    ]

    login_resp = client.post(
        "/auth/login",
        json={"username": "owner1", "password": "owner123"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    avail_resp = client.get(
        "/model/available",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert avail_resp.status_code == 200
    assert avail_resp.json()["available_weights"] == ["lgbm_grocery_i.joblib"]

    serving_client["main"].MODEL_CACHE["dummy"] = object()
    reload_resp = client.post("/model/reload")
    assert reload_resp.status_code == 200
    assert serving_client["main"].MODEL_CACHE == {}
