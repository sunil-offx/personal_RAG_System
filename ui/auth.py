"""Hardened user & admin authentication (bcrypt + HMAC-signed session cookies)."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import bcrypt

from ui.persistence import (
    USERS_LOCAL_FILE,
    get_firestore_db,
    load_json_data,
    record_admin_login,
    save_json_data,
)

_EPHEMERAL_SECRET = secrets.token_hex(32)


def _get_cookie_secret() -> bytes:
    secret = os.environ.get("GENRAG_AUTH_SECRET") or _EPHEMERAL_SECRET
    return secret.encode("utf-8")


def hash_password(password: str) -> str:
    pw_bytes = password.strip().encode("utf-8")
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, stored_hash: str) -> Tuple[bool, bool]:
    """
    Verifies bcrypt or legacy unsalted SHA-256 hash.
    Returns (is_valid, needs_rehash_to_bcrypt).
    """
    clean_pw = password.strip()
    if not stored_hash:
        return False, False
    if stored_hash.startswith("$2"):
        try:
            ok = bcrypt.checkpw(clean_pw.encode("utf-8"), stored_hash.encode("utf-8"))
            return ok, False
        except Exception:
            return False, False
    legacy_sha = hashlib.sha256(clean_pw.encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy_sha, stored_hash), True


def sign_cookie_value(username: str) -> str:
    sig = hmac.new(_get_cookie_secret(), username.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{username}|{sig}"


def verify_cookie_value(cookie_val: Optional[str]) -> Optional[str]:
    if not cookie_val or "|" not in cookie_val:
        return None
    username, sig = cookie_val.rsplit("|", 1)
    expected = hmac.new(_get_cookie_secret(), username.encode("utf-8"), hashlib.sha256).hexdigest()
    if hmac.compare_digest(sig, expected):
        return username
    return None


def check_is_admin(user_email: Optional[str]) -> bool:
    if not user_email:
        return False
    clean_user = str(user_email).strip().lower()
    admin_email = os.environ.get("ADMIN_EMAIL", "admin").strip().lower()
    if clean_user == admin_email:
        return True
    for i in range(1, 9):
        adm = (os.environ.get(f"ADMIN_EMAIL_{i}") or "").strip().lower()
        if adm and clean_user == adm:
            return True
    return False


def authenticate_user(email: str, password: str) -> Tuple[bool, Optional[str]]:
    clean_email = (email or "").strip().lower()
    clean_password = (password or "").strip()

    admin_email = os.environ.get("ADMIN_EMAIL", "admin").strip().lower()
    admin_password = os.environ.get("ADMIN_PASSWORD", "myadminsecret").strip()
    if secrets.compare_digest(clean_email, admin_email) and secrets.compare_digest(
        clean_password, admin_password
    ):
        record_admin_login(admin_email)
        return True, admin_email

    for i in range(1, 9):
        adm_email = (os.environ.get(f"ADMIN_EMAIL_{i}") or "").strip().lower()
        adm_password = (os.environ.get(f"ADMIN_PASSWORD_{i}") or "").strip()
        if (
            adm_email
            and adm_password
            and secrets.compare_digest(clean_email, adm_email)
            and secrets.compare_digest(clean_password, adm_password)
        ):
            record_admin_login(adm_email)
            return True, adm_email

    local_users = load_json_data(USERS_LOCAL_FILE, {})
    now_iso = datetime.now(timezone.utc).isoformat()
    if clean_email in local_users:
        rec = local_users[clean_email]
        valid, needs_rehash = verify_password(clean_password, rec.get("password_hash", ""))
        if valid:
            rec["last_login"] = now_iso
            if needs_rehash:
                rec["password_hash"] = hash_password(clean_password)
            save_json_data(USERS_LOCAL_FILE, local_users)
            return True, clean_email

    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("users").where("email", "==", clean_email).limit(1).stream():
                data = doc.to_dict()
                valid, needs_rehash = verify_password(clean_password, data.get("password_hash", ""))
                if valid:
                    updates = {"last_login": now_iso}
                    if needs_rehash:
                        updates["password_hash"] = hash_password(clean_password)
                    try:
                        doc.reference.update(updates)
                    except Exception:
                        pass
                    data.update(updates)
                    local_users[clean_email] = data
                    save_json_data(USERS_LOCAL_FILE, local_users)
                    return True, clean_email
    except Exception:
        pass

    return False, None


def create_user(email: str, password: str) -> bool:
    clean_email = (email or "").strip().lower()
    clean_password = (password or "").strip()
    if not clean_email or not clean_password:
        return False

    local_users = load_json_data(USERS_LOCAL_FILE, {})
    if clean_email in local_users:
        return False

    now_iso = datetime.now(timezone.utc).isoformat()
    new_record = {
        "email": clean_email,
        "password_hash": hash_password(clean_password),
        "created_at": now_iso,
        "last_login": now_iso,
    }

    try:
        db = get_firestore_db()
        if db:
            for _ in db.collection("users").where("email", "==", clean_email).limit(1).stream():
                return False
            db.collection("users").add(new_record)
    except Exception:
        pass

    local_users[clean_email] = new_record
    save_json_data(USERS_LOCAL_FILE, local_users)
    return True
