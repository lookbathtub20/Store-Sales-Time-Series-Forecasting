import pytest
from fastapi.testclient import TestClient

BASE_FIELDS = {"date", "store_nbr", "family", "predicted_sales"}
ADMIN_ONLY = {"model_version", "confidence_score"}


@pytest.fixture
def client(load_module):
    module = load_module("serving_main", "serving_api/main.py")
    return TestClient(module.app)


def get(client, token):
    return client.get("/gold/predictions", headers={"X-API-Token": token})


def test_missing_token_header_is_422(client):
    assert client.get("/gold/predictions").status_code == 422


def test_invalid_token_is_401(client):
    resp = get(client, "nope")
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Invalid token"


def test_admin_sees_all_stores_with_model_fields(client):
    rows = get(client, "admin-token").json()
    assert {r["store_nbr"] for r in rows} == {1, 2}
    assert all(set(r) == BASE_FIELDS | ADMIN_ONLY for r in rows)


def test_analyst_sees_all_stores_without_model_fields(client):
    rows = get(client, "analyst-token").json()
    assert {r["store_nbr"] for r in rows} == {1, 2}
    assert all(set(r) == BASE_FIELDS for r in rows)


def test_store_manager_sees_only_own_store_without_model_fields(client):
    rows = get(client, "manager-token").json()
    assert rows and {r["store_nbr"] for r in rows} == {1}
    assert all(set(r) == BASE_FIELDS for r in rows)
