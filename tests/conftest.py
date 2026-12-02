import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root():
    return ROOT


@pytest.fixture
def azure_conn_str():
    # Parses without any network call
    return (
        "DefaultEndpointsProtocol=https;AccountName=test;"
        "AccountKey=dGVzdA==;EndpointSuffix=core.windows.net"
    )


@pytest.fixture
def load_module():
    """Load a file by path under a unique name (both APIs are called main.py)."""

    def _load(name, relative_path):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return _load
