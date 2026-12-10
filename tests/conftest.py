import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(db_path=tmp_path / "test.db", max_upload_mb=1)


@pytest.fixture()
def client(settings) -> TestClient:
    return TestClient(create_app(settings))
