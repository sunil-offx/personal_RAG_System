"""Unified persistence layer (local JSON + optional Firestore gated by ENABLE_FIRESTORE)."""

from __future__ import annotations

import json
import os
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from genrag.core.config import get_settings
from genrag.security import audit_chain

USERS_LOCAL_FILE = "users_local.json"
ADMIN_LOGINS_LOCAL_FILE = "admin_logins_local.json"
ROOMS_LOCAL_FILE = "rooms_local.json"
ADMIN_PROFILES_LOCAL_FILE = "admin_profiles_local.json"
UPLOADS_LOCAL_FILE = "uploads_local.json"
HISTORY_LOCAL_FILE = "history_local.json"
ROOM_VISITS_LOCAL_FILE = "room_visits_local.json"
STUDENT_QUERIES_LOCAL_FILE = "student_queries_local.json"


def load_json_data(filepath: str, default: Any) -> Any:
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json_data(filepath: str, data: Any) -> None:
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def get_firestore_db():
    if os.environ.get("ENABLE_FIRESTORE", "false").lower() not in ("true", "1"):
        return None
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            key_path = os.environ.get("FIREBASE_KEY_PATH", "firebase_key.json")
            cred = None
            try:
                import streamlit as st

                if hasattr(st, "secrets") and "FIREBASE_KEY" in st.secrets:
                    key_dict = json.loads(st.secrets["FIREBASE_KEY"])
                    cred = credentials.Certificate(key_dict)
            except Exception:
                pass
            if cred is None and os.path.exists(key_path):
                cred = credentials.Certificate(key_path)
            if cred is None:
                return None
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except Exception:
        return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_admin_login(email: str) -> None:
    clean_email = (email or "").strip().lower()
    logins = load_json_data(ADMIN_LOGINS_LOCAL_FILE, [])
    logins.insert(0, {"email": clean_email, "login_at": _now_iso()})
    save_json_data(ADMIN_LOGINS_LOCAL_FILE, logins[:100])

    try:
        db = get_firestore_db()
        if db:
            db.collection("admin_logins").add({"email": clean_email, "login_at": _now_iso()})
    except Exception:
        pass

    try:
        audit_chain.record_audit_event(clean_email, "ADMIN_LOGIN", {"status": "SUCCESS"})
    except Exception:
        pass


def load_admin_logins() -> List[Dict[str, Any]]:
    try:
        db = get_firestore_db()
        if db:
            from firebase_admin import firestore

            docs = (
                db.collection("admin_logins")
                .order_by("login_at", direction=firestore.Query.DESCENDING)
                .limit(50)
                .stream()
            )
            items = [
                {"Email": d.to_dict().get("email"), "Login Time": d.to_dict().get("login_at")}
                for d in docs
            ]
            if items:
                return items
    except Exception:
        pass
    local_data = load_json_data(ADMIN_LOGINS_LOCAL_FILE, [])
    return [{"Email": d.get("email"), "Login Time": d.get("login_at")} for d in local_data]


def record_student_query(email: str, room_code: str, question: str) -> None:
    rec = {
        "email": (email or "").strip().lower(),
        "room_code": (room_code or "").strip().upper(),
        "question": question.strip(),
        "asked_at": _now_iso(),
    }
    queries = load_json_data(STUDENT_QUERIES_LOCAL_FILE, [])
    queries.append(rec)
    save_json_data(STUDENT_QUERIES_LOCAL_FILE, queries[-500:])

    try:
        db = get_firestore_db()
        if db:
            db.collection("student_queries").add(rec)
    except Exception:
        pass


def load_student_analytics(
    room_code: Optional[str] = None, user_email: Optional[str] = None
) -> Dict[str, Any]:
    clean_code = (room_code or "").strip().upper() if room_code else None
    clean_user = (user_email or "").strip().lower() if user_email else None

    queries = []
    for q in load_json_data(STUDENT_QUERIES_LOCAL_FILE, []):
        if clean_code and q.get("room_code") != clean_code:
            continue
        if clean_user and q.get("email") != clean_user:
            continue
        queries.append(q)

    try:
        db = get_firestore_db()
        if db:
            q_ref = db.collection("student_queries")
            if clean_code:
                q_ref = q_ref.where("room_code", "==", clean_code)
            if clean_user:
                q_ref = q_ref.where("email", "==", clean_user)
            for d in q_ref.stream():
                qd = d.to_dict()
                if qd not in queries:
                    queries.append(qd)
    except Exception:
        pass

    stopwords = {
        "what", "is", "how", "the", "a", "an", "explain", "in", "to", "for", "of",
        "and", "can", "you", "why", "does", "are", "with", "between", "difference",
        "tell", "about", "me", "from", "that", "this", "which",
    }
    words: List[str] = []
    question_texts: List[str] = []
    for item in queries:
        text = item.get("question", "").lower()
        question_texts.append(text)
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text)
        words.extend([w for w in tokens if w not in stopwords])

    top_topics = Counter(words).most_common(8)
    repeated = [q for q, count in Counter(question_texts).items() if count > 1]
    return {
        "total_queries": len(queries),
        "top_topics": top_topics,
        "repeated_inquiries": repeated[:5],
        "recent_queries": queries[-10:],
    }


def load_users() -> List[Dict[str, Any]]:
    users_dict = dict(load_json_data(USERS_LOCAL_FILE, {}))
    try:
        db = get_firestore_db()
        if db:
            for d in db.collection("users").stream():
                u = d.to_dict()
                em = u.get("email")
                if em and em not in users_dict:
                    users_dict[em] = u
    except Exception:
        pass
    return [
        {
            "Email": u.get("email"),
            "Sign Up Date": u.get("created_at", "N/A"),
            "Last Login": u.get("last_login", "Never"),
        }
        for u in users_dict.values()
    ]


def update_user_profile(email: str, name: str, dob: str, register_number: str) -> None:
    clean_email = (email or "").strip().lower()
    users = load_json_data(USERS_LOCAL_FILE, {})
    if clean_email in users:
        users[clean_email].update({"name": name, "dob": dob, "register_number": register_number})
        save_json_data(USERS_LOCAL_FILE, users)
    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("users").where("email", "==", clean_email).limit(1).stream():
                doc.reference.update({"name": name, "dob": dob, "register_number": register_number})
    except Exception:
        pass


def get_user_profile(email: str) -> Dict[str, str]:
    clean_email = (email or "").strip().lower()
    users = load_json_data(USERS_LOCAL_FILE, {})
    if clean_email in users and users[clean_email].get("name"):
        rec = users[clean_email]
        return {
            "name": rec.get("name", ""),
            "dob": rec.get("dob", ""),
            "register_number": rec.get("register_number", ""),
        }
    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("users").where("email", "==", clean_email).limit(1).stream():
                data = doc.to_dict()
                return {
                    "name": data.get("name", ""),
                    "dob": data.get("dob", ""),
                    "register_number": data.get("register_number", ""),
                }
    except Exception:
        pass
    if clean_email in users:
        rec = users[clean_email]
        return {
            "name": rec.get("name", ""),
            "dob": rec.get("dob", ""),
            "register_number": rec.get("register_number", ""),
        }
    return {"name": "", "dob": "", "register_number": ""}


def set_user_room(email: str, room_code: str) -> None:
    clean_email = (email or "").strip().lower()
    clean_code = (room_code or "").strip().upper()
    users = load_json_data(USERS_LOCAL_FILE, {})
    if clean_email in users:
        users[clean_email]["current_room"] = clean_code
        save_json_data(USERS_LOCAL_FILE, users)
    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("users").where("email", "==", clean_email).limit(1).stream():
                doc.reference.update({"current_room": clean_code})
    except Exception:
        pass


def create_room(room_code: str, created_by: str) -> bool:
    clean_code = (room_code or "").strip().upper()
    clean_by = (created_by or "").strip().lower()
    if not clean_code:
        return False
    rooms_data = load_json_data(ROOMS_LOCAL_FILE, {})
    if clean_code in rooms_data:
        return False

    room_record = {"room_code": clean_code, "created_by": clean_by, "created_at": _now_iso()}
    rooms_data[clean_code] = room_record
    save_json_data(ROOMS_LOCAL_FILE, rooms_data)

    study_dir = get_settings().study_dir
    (study_dir / clean_code).mkdir(parents=True, exist_ok=True)

    try:
        db = get_firestore_db()
        if db:
            db.collection("rooms").add(room_record)
    except Exception:
        pass

    try:
        audit_chain.record_audit_event(clean_by, "CREATE_ROOM", {"room_code": clean_code})
    except Exception:
        pass
    return True


def delete_room_db(room_code: str, actor: str = "admin") -> None:
    clean_code = (room_code or "").strip().upper()
    rooms_data = load_json_data(ROOMS_LOCAL_FILE, {})
    if clean_code in rooms_data:
        del rooms_data[clean_code]
        save_json_data(ROOMS_LOCAL_FILE, rooms_data)
    try:
        db = get_firestore_db()
        if db:
            for d in db.collection("rooms").where("room_code", "==", clean_code).stream():
                d.reference.delete()
    except Exception:
        pass
    try:
        audit_chain.record_audit_event(actor, "DELETE_ROOM", {"room_code": clean_code})
    except Exception:
        pass


def load_rooms(admin_email: Optional[str] = None) -> List[str]:
    clean_admin = (admin_email or "").strip().lower() if admin_email else None
    rooms_data = load_json_data(ROOMS_LOCAL_FILE, {})
    study_dir = get_settings().study_dir
    if study_dir.exists():
        for d in study_dir.iterdir():
            if d.is_dir() and d.name not in rooms_data:
                rooms_data[d.name] = {
                    "room_code": d.name,
                    "created_by": clean_admin or "admin",
                    "created_at": _now_iso(),
                }
        save_json_data(ROOMS_LOCAL_FILE, rooms_data)

    try:
        db = get_firestore_db()
        if db:
            query = db.collection("rooms")
            if clean_admin:
                query = query.where("created_by", "==", clean_admin)
            for d in query.stream():
                rd = d.to_dict()
                rc = rd.get("room_code")
                if rc and rc not in rooms_data:
                    rooms_data[rc] = rd
    except Exception:
        pass

    filtered = []
    for r in rooms_data.values():
        if clean_admin and r.get("created_by") and r.get("created_by") != clean_admin:
            continue
        filtered.append(r)
    filtered.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return [r.get("room_code") for r in filtered if r.get("room_code")]


def check_room_exists(room_code: str) -> bool:
    clean_code = (room_code or "").strip().upper()
    if not clean_code:
        return False
    rooms_data = load_json_data(ROOMS_LOCAL_FILE, {})
    if clean_code in rooms_data:
        return True
    if (get_settings().study_dir / clean_code).is_dir():
        return True
    try:
        db = get_firestore_db()
        if db:
            for _ in db.collection("rooms").where("room_code", "==", clean_code).limit(1).stream():
                return True
    except Exception:
        pass
    return False


def update_admin_profile(email: str, name: str) -> None:
    clean_email = (email or "").strip().lower()
    profiles = load_json_data(ADMIN_PROFILES_LOCAL_FILE, {})
    profiles[clean_email] = {"name": name}
    save_json_data(ADMIN_PROFILES_LOCAL_FILE, profiles)
    try:
        db = get_firestore_db()
        if db:
            docs = db.collection("admins").where("email", "==", clean_email).limit(1).stream()
            found = False
            for doc in docs:
                doc.reference.update({"name": name})
                found = True
            if not found:
                db.collection("admins").add({"email": clean_email, "name": name})
    except Exception:
        pass


def get_admin_profile(email: str) -> str:
    clean_email = (email or "").strip().lower()
    profiles = load_json_data(ADMIN_PROFILES_LOCAL_FILE, {})
    if clean_email in profiles and profiles[clean_email].get("name"):
        return profiles[clean_email].get("name", "")
    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("admins").where("email", "==", clean_email).limit(1).stream():
                return doc.to_dict().get("name", "")
    except Exception:
        pass
    return ""


def get_room_creator(room_code: str) -> str:
    clean_code = (room_code or "").strip().upper()
    rooms_data = load_json_data(ROOMS_LOCAL_FILE, {})
    if clean_code in rooms_data:
        creator_email = rooms_data[clean_code].get("created_by", "")
        if creator_email:
            admin_name = get_admin_profile(creator_email)
            return f"{admin_name} ({creator_email})" if admin_name else creator_email
    try:
        db = get_firestore_db()
        if db:
            for doc in db.collection("rooms").where("room_code", "==", clean_code).limit(1).stream():
                creator_email = doc.to_dict().get("created_by", "")
                if creator_email:
                    admin_name = get_admin_profile(creator_email)
                    return f"{admin_name} ({creator_email})" if admin_name else creator_email
    except Exception:
        pass
    return "Admin"


def get_room_student_counts(admin_email: str) -> List[Dict[str, Any]]:
    rooms = load_rooms(admin_email)
    room_counts = {r: 0 for r in rooms}
    local_users = load_json_data(USERS_LOCAL_FILE, {})
    for u in local_users.values():
        r = u.get("current_room")
        if r in room_counts:
            room_counts[r] += 1
    try:
        db = get_firestore_db()
        if db:
            for u in db.collection("users").stream():
                data = u.to_dict()
                r = data.get("current_room")
                em = data.get("email")
                if em not in local_users and r in room_counts:
                    room_counts[r] += 1
    except Exception:
        pass
    return [{"Room Code": r, "Students Joined": room_counts[r]} for r in rooms]


def record_room_visit(email: str, room_code: str) -> None:
    clean_email = (email or "").strip().lower()
    clean_code = (room_code or "").strip().upper()
    visits = load_json_data(ROOM_VISITS_LOCAL_FILE, [])
    visits.append({"email": clean_email, "room_code": clean_code, "visited_at": _now_iso()})
    save_json_data(ROOM_VISITS_LOCAL_FILE, visits[-1000:])
    try:
        db = get_firestore_db()
        if db:
            db.collection("room_visits").add(
                {"email": clean_email, "room_code": clean_code, "visited_at": _now_iso()}
            )
    except Exception:
        pass


def get_user_joined_rooms(email: str) -> List[str]:
    clean_email = (email or "").strip().lower()
    rooms = set()
    for v in load_json_data(ROOM_VISITS_LOCAL_FILE, []):
        if v.get("email") == clean_email and v.get("room_code"):
            rooms.add(v.get("room_code"))
    try:
        db = get_firestore_db()
        if db:
            for d in db.collection("room_visits").where("email", "==", clean_email).stream():
                r = d.to_dict().get("room_code")
                if r:
                    rooms.add(r)
    except Exception:
        pass
    return sorted(rooms)


def get_room_visits_data(admin_email: str, timeframe: str):
    import pandas as pd

    rooms = load_rooms(admin_email)
    if not rooms:
        return pd.DataFrame()
    data = [v for v in load_json_data(ROOM_VISITS_LOCAL_FILE, []) if v.get("room_code") in rooms]
    try:
        db = get_firestore_db()
        if db:
            for d in db.collection("room_visits").stream():
                v = d.to_dict()
                if v.get("room_code") in rooms and v not in data:
                    data.append(v)
    except Exception:
        pass
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["visited_at"] = pd.to_datetime(df["visited_at"])
    if timeframe == "Daily":
        df["period"] = df["visited_at"].dt.strftime("%Y-%m-%d")
    elif timeframe == "Weekly":
        df["period"] = df["visited_at"].dt.strftime("%G-W%V")
    else:
        df["period"] = df["visited_at"].dt.strftime("%Y-%m")
    grouped = df.groupby(["period", "room_code"]).size().reset_index(name="count")
    return grouped.pivot(index="period", columns="room_code", values="count").fillna(0)


def record_upload(filename: str, original_name: str, size_bytes: int) -> None:
    rec = {
        "filename": filename,
        "original_name": original_name,
        "size_bytes": size_bytes,
        "uploaded_at": _now_iso(),
    }
    uploads = load_json_data(UPLOADS_LOCAL_FILE, [])
    uploads.insert(0, rec)
    save_json_data(UPLOADS_LOCAL_FILE, uploads[:200])
    try:
        db = get_firestore_db()
        if db:
            db.collection("uploads").add(rec)
    except Exception:
        pass


def load_uploads():
    local_uploads = load_json_data(UPLOADS_LOCAL_FILE, [])
    try:
        db = get_firestore_db()
        if db:
            from firebase_admin import firestore

            docs = db.collection("uploads").order_by("uploaded_at", direction=firestore.Query.DESCENDING).stream()
            items = [
                (
                    d.to_dict().get("filename"),
                    d.to_dict().get("original_name"),
                    d.to_dict().get("size_bytes", 0),
                    d.to_dict().get("uploaded_at"),
                )
                for d in docs
            ]
            if items:
                return items
    except Exception:
        pass
    return [
        (d.get("filename"), d.get("original_name"), d.get("size_bytes", 0), d.get("uploaded_at"))
        for d in local_uploads
    ]


def save_history(username: str, question: str, answer: str) -> None:
    clean_user = (username or "").strip().lower()
    rec = {
        "id": str(uuid.uuid4())[:8],
        "username": clean_user,
        "question": question,
        "answer": answer,
        "pinned": 0,
        "created_at": _now_iso(),
    }
    history_list = load_json_data(HISTORY_LOCAL_FILE, [])
    history_list.append(rec)
    save_json_data(HISTORY_LOCAL_FILE, history_list[-500:])
    try:
        db = get_firestore_db()
        if db:
            db.collection("history").add(rec)
    except Exception:
        pass
