import os
import sys

# Allow running `pytest wgp_fastapi/tests` from the repository root without installing the package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    """The API app with task submission stubbed out: no model is ever loaded or generated."""
    from wgp_fastapi.api import routes

    monkeypatch.setattr(routes, "_queue_task", lambda settings, endpoint=None: f"task-{endpoint}")
    return TestClient(routes.app)
