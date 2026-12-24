"""Regression tests for API and admin authentication defaults."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPBasicCredentials

from api.deps import get_current_admin, verify_api_key


def test_api_key_required(monkeypatch):
    monkeypatch.delenv("GENRAG_API_KEY", raising=False)
    with pytest.raises(HTTPException) as exc:
        verify_api_key(None, SimpleNamespace(api_key=None))
    assert exc.value.status_code == 503
    with pytest.raises(HTTPException) as exc:
        verify_api_key("wrong", SimpleNamespace(api_key="secret"))
    assert exc.value.status_code == 401
    verify_api_key("secret", SimpleNamespace(api_key="secret"))


def test_admin_requires_configured_credentials(monkeypatch):
    for key in ["ADMIN_EMAIL", "ADMIN_PASSWORD"] + [
        f"ADMIN_{field}_{i}" for i in range(1, 9) for field in ("EMAIL", "PASSWORD")
    ]:
        monkeypatch.delenv(key, raising=False)
    credentials = HTTPBasicCredentials(username="admin", password="myadminsecret")
    with pytest.raises(HTTPException) as exc:
        get_current_admin(credentials)
    assert exc.value.status_code == 503
    monkeypatch.setenv("ADMIN_EMAIL", "owner")
    monkeypatch.setenv("ADMIN_PASSWORD", "configured-secret")
    with pytest.raises(HTTPException) as exc:
        get_current_admin(credentials)
    assert exc.value.status_code == 403
    assert get_current_admin(HTTPBasicCredentials(username="owner", password="configured-secret")) == "owner"
