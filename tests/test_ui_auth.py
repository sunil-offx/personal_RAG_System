"""Unit tests for UI authentication (bcrypt + legacy migration + signed cookies) and app imports."""

from __future__ import annotations

import hashlib
import importlib

from ui import auth, persistence


def test_bcrypt_legacy_migration_and_signed_cookies(tmp_path, monkeypatch):
    users_file = str(tmp_path / "users.json")
    monkeypatch.setattr(persistence, "USERS_LOCAL_FILE", users_file)
    monkeypatch.setattr(auth, "USERS_LOCAL_FILE", users_file)
    monkeypatch.setenv("GENRAG_AUTH_SECRET", "unit-test-secret-key")

    # 1. Legacy SHA-256 user auto-migrates to bcrypt on login
    legacy_hash = hashlib.sha256(b"pass123").hexdigest()
    persistence.save_json_data(users_file, {"student@iitm.ac.in": {"email": "student@iitm.ac.in", "password_hash": legacy_hash}})

    ok, email = auth.authenticate_user("student@iitm.ac.in", "pass123")
    assert ok and email == "student@iitm.ac.in"
    migrated = persistence.load_json_data(users_file, {})
    assert migrated["student@iitm.ac.in"]["password_hash"].startswith("$2")

    # 2. New user created with bcrypt directly
    assert auth.create_user("new@iitm.ac.in", "secret99")
    ok2, _ = auth.authenticate_user("new@iitm.ac.in", "secret99")
    assert ok2
    bad_ok, _ = auth.authenticate_user("new@iitm.ac.in", "wrongpass")
    assert not bad_ok

    # 3. Signed cookies reject tampering
    signed = auth.sign_cookie_value("new@iitm.ac.in")
    assert auth.verify_cookie_value(signed) == "new@iitm.ac.in"
    assert auth.verify_cookie_value("admin|forgedsignature") is None
    assert auth.verify_cookie_value("new@iitm.ac.in") is None


def test_backward_compatible_entrypoints_import_cleanly():
    import admin_webhook
    import supabase_storage_util
    import web_app

    importlib.reload(admin_webhook)
    importlib.reload(supabase_storage_util)
    assert hasattr(web_app, "main")
    assert hasattr(admin_webhook, "app")
