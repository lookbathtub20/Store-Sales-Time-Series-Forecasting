import math
import runpy
import sys
import types

import pandas as pd
import pytest

DAY = "2017-08-16"


def csv(**cols):
    return pd.DataFrame(cols).to_csv(index=False).encode()


def make_files(train=True):
    files = {
        f"stores/{DAY}/stores.csv": csv(
            store_nbr=[1, 2], city=["Quito", "Cuenca"], state=["P", "A"],
            type=["D", "B"], cluster=[13, 10],
        ),
        f"oil/{DAY}/oil.csv": csv(
            date=["2017-08-14", "2017-08-15"], dcoilwtico=[47.5, None]
        ),
        f"transactions/{DAY}/transactions.csv": csv(
            date=["2017-08-14"], store_nbr=[1], transactions=[100]
        ),
        # two rows on the same date: the script keeps the first
        f"holidays_events/{DAY}/holidays_events.csv": csv(
            date=["2017-08-15", "2017-08-15"], type=["Holiday", "Event"],
            locale=["National", "National"], transferred=[False, False],
        ),
    }
    if train:
        files[f"train/{DAY}/train.csv"] = csv(
            id=[0, 1, 2],
            date=["2017-08-14", "2017-08-15", "2017-08-15"],
            store_nbr=[1, 1, 2], family=["A", "A", "B"],
            sales=[1.0, 2.0, 3.0], onpromotion=[0, 1, 0],
        )
    return files


class FakeBlobContainer:
    def __init__(self, files):
        self.files = files

    def list_blobs(self, name_starts_with=""):
        return [
            types.SimpleNamespace(name=n)
            for n in sorted(self.files)
            if n.startswith(name_starts_with)
        ]

    def download_blob(self, name):
        return types.SimpleNamespace(readall=lambda: self.files[name])


class FakeCosmosContainer:
    def __init__(self, fail_ids=()):
        self.items, self.fail_ids = [], set(fail_ids)

    def upsert_item(self, doc):
        if doc["id"] in self.fail_ids:
            raise RuntimeError("boom")
        self.items.append(doc)


@pytest.fixture
def run_etl(monkeypatch, project_root):
    def _run(files, cosmos=None):
        cosmos = cosmos or FakeCosmosContainer()

        blob_mod = types.ModuleType("azure.storage.blob")
        blob_mod.BlobServiceClient = types.SimpleNamespace(
            from_connection_string=lambda _cs: types.SimpleNamespace(
                get_container_client=lambda _name: FakeBlobContainer(files)
            )
        )

        class FakeCosmosClient:
            def __init__(self, *args, **kwargs):
                pass

            def create_database_if_not_exists(self, id):
                return types.SimpleNamespace(
                    create_container_if_not_exists=lambda id, partition_key: cosmos
                )

        cosmos_mod = types.ModuleType("azure.cosmos")
        cosmos_mod.CosmosClient = FakeCosmosClient
        cosmos_mod.PartitionKey = lambda path: path

        dotenv_mod = types.ModuleType("dotenv")
        dotenv_mod.load_dotenv = lambda *a, **k: False  # ignore a developer's .env

        for name, mod in {
            "azure": types.ModuleType("azure"),
            "azure.storage": types.ModuleType("azure.storage"),
            "azure.storage.blob": blob_mod,
            "azure.cosmos": cosmos_mod,
            "dotenv": dotenv_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        for key, val in {
            "AZURE_STORAGE_CONNECTION_STRING": "x", "COSMOS_ENDPOINT": "e",
            "COSMOS_KEY": "k", "COSMOS_DATABASE": "testdb",
        }.items():
            monkeypatch.setenv(key, val)

        ns = runpy.run_path(str(project_root / "medallion_etl" / "blob_to_bronze.py"))
        return ns, cosmos

    return _run


def test_left_joins_keep_row_count_despite_duplicate_holiday_dates(run_etl):
    ns, _ = run_etl(make_files())
    df = ns["bronze_df"]
    assert len(df) == 3
    assert "store_type" in df.columns and "type" not in df.columns
    assert set(df.loc[df["date"] == "2017-08-15", "holiday_type"]) == {"Holiday"}


def test_unmatched_joins_are_null_not_dropped(run_etl):
    _, cosmos = run_etl(make_files())
    by_id = {d["id"]: d for d in cosmos.items}
    assert by_id["0"]["holiday_type"] is None
    assert by_id["1"]["dcoilwtico"] is None
    assert by_id["2"]["transactions"] is None  # no transactions row for store 2


def test_records_are_json_safe_and_all_upserted(run_etl):
    _, cosmos = run_etl(make_files())
    assert len(cosmos.items) == 3
    for doc in cosmos.items:
        assert isinstance(doc["id"], str)
        assert not any(isinstance(v, float) and math.isnan(v) for v in doc.values())


def test_falls_back_to_test_csv_when_train_missing(run_etl, capsys):
    files = make_files(train=False)
    files[f"test/{DAY}/test.csv"] = csv(
        id=[10], date=["2017-08-16"], store_nbr=[1], family=["A"], onpromotion=[0]
    )
    ns, _ = run_etl(files)
    assert "sales" not in ns["bronze_df"].columns
    assert len(ns["bronze_df"]) == 1
    assert "Falling back to test.csv" in capsys.readouterr().out


def test_missing_dimension_table_raises(run_etl):
    files = make_files()
    del files[f"stores/{DAY}/stores.csv"]
    with pytest.raises(FileNotFoundError, match="stores/"):
        run_etl(files)


def test_uses_latest_dated_blob(run_etl):
    files = make_files()
    files["train/2017-08-15/train.csv"] = csv(
        id=[99], date=["2017-08-15"], store_nbr=[1], family=["A"],
        sales=[9.0], onpromotion=[0],
    )
    ns, _ = run_etl(files)
    assert len(ns["bronze_df"]) == 3  # the 08-16 file, not the 1-row 08-15 file


def test_failed_upserts_are_counted_and_do_not_abort(run_etl, capsys):
    _, cosmos = run_etl(make_files(), FakeCosmosContainer(fail_ids={"1"}))
    assert len(cosmos.items) == 2
    assert "Failed: 1" in capsys.readouterr().out
