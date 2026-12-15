"""Main Streamlit UI coordinator preserving theme, signed cookie auth, and modular views."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta, timezone

import streamlit as st
from dotenv import load_dotenv

from api.deps import ServiceContainer
from genrag.core.config import get_settings, reload_settings
from ui.admin_views import render_admin_panel
from ui.auth import (
    authenticate_user,
    check_is_admin,
    create_user,
    sign_cookie_value,
    verify_cookie_value,
)
from ui.student_views import render_student_panel

load_dotenv(override=True)


def _env_fingerprint() -> str:
    load_dotenv(override=True)
    raw = "|".join([
        os.environ.get("GENRAG_LLM_PROVIDER", ""),
        os.environ.get("GROQ_API_KEY", ""),
        os.environ.get("GROQ_MODEL", ""),
        os.environ.get("GENRAG_REASONING_MODEL", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@st.cache_resource
def get_service_container(config_fingerprint: str) -> ServiceContainer:
    return ServiceContainer(reload_settings())


def _get_cookie_manager():
    if "cookie_manager" not in st.session_state:
        try:
            import extra_streamlit_components as stx

            st.session_state["cookie_manager"] = stx.CookieManager(key="auth")
        except Exception:
            st.session_state["cookie_manager"] = None
    return st.session_state.get("cookie_manager")


def _ensure_user_signed_in() -> None:
    now = datetime.now(timezone.utc)
    username = st.session_state.get("username")
    if not username:
        try:
            cm = _get_cookie_manager()
            if cm:
                raw_cookie = cm.get("auth_username")
                verified = verify_cookie_value(raw_cookie)
                if verified:
                    st.session_state["username"] = verified
                    st.session_state["is_admin"] = check_is_admin(verified)
                    st.session_state["signed_in_expires"] = now + timedelta(days=30)
                    st.rerun()
        except Exception:
            pass

    expires = st.session_state.get("signed_in_expires")
    if isinstance(expires, str):
        try:
            expires = datetime.fromisoformat(expires)
        except ValueError:
            expires = None

    if username and expires and expires > now:
        return

    if "login_mode" not in st.session_state:
        st.session_state["login_mode"] = "signin"
    mode = st.session_state["login_mode"]

    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #070B15 0%, #0F172A 50%, #1E3A8A 100%) !important; }
        [data-testid="stHeader"], [data-testid="stToolbar"] { display: none !important; }
        [data-testid="stMainBlockContainer"] { max-width: 520px !important; margin: auto !important; padding-top: 2rem !important; }
        [data-testid="stForm"] { background: rgba(15, 23, 42, 0.85) !important; border: 1px solid rgba(14, 165, 233, 0.4) !important; border-radius: 16px !important; padding: 2rem 1.8rem !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='text-align:center;padding:1rem 0;'><div style='font-size:3rem;'>📚</div>"
        "<div style='font-size:1.9rem;font-weight:700;color:#0ea5e9;'>GenRAG Study Assistant</div>"
        "<div style='font-size:0.92rem;color:#94a3b8;'>Adaptive Agentic Retrieval-Augmented Learning Companion</div></div>",
        unsafe_allow_html=True,
    )

    with st.form("auth_form", clear_on_submit=False):
        if mode == "signup":
            st.subheader("Create an Account")
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            if st.form_submit_button("Create Account", use_container_width=True, type="primary"):
                if not email or not password:
                    st.error("Please enter email and password.")
                elif create_user(email, password):
                    st.success("Account created! You can now sign in.")
                    st.session_state["login_mode"] = "signin"
                    st.rerun()
                else:
                    st.error("Account already exists or invalid input.")
        else:
            st.subheader("Welcome Back")
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            remember_me = st.checkbox("Remember me for 30 days", value=True)
            if st.form_submit_button("Sign In", use_container_width=True, type="primary"):
                ok, user_email = authenticate_user(email, password)
                if ok and user_email:
                    st.session_state["username"] = user_email
                    st.session_state["is_admin"] = check_is_admin(user_email)
                    st.session_state["signed_in_expires"] = now + timedelta(days=30)
                    try:
                        cm = _get_cookie_manager()
                        if cm:
                            if remember_me:
                                cm.set(
                                    "auth_username",
                                    sign_cookie_value(user_email),
                                    expires_at=now + timedelta(days=30),
                                )
                            else:
                                cm.delete("auth_username")
                    except Exception:
                        pass
                    st.rerun()
                else:
                    st.error("Invalid credentials.")

    if mode == "signup":
        if st.button("Already have an account? Sign In", use_container_width=True):
            st.session_state["login_mode"] = "signin"
            st.rerun()
    else:
        if st.button("Need an account? Create an Account", use_container_width=True):
            st.session_state["login_mode"] = "signup"
            st.rerun()

    st.stop()


def main() -> None:
    st.set_page_config(
        page_title="GenRAG Study Material Assistant",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #070B15 0%, #0F172A 50%, #1E3A8A 100%) !important; color: #F0F6FF !important; }
        [data-testid="stSidebar"] { background: linear-gradient(180deg, #0A0F1D 0%, #1E3A8A 100%) !important; border-right: 1px solid rgba(14, 165, 233, 0.2) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    load_dotenv(override=True)
    if not os.environ.get("GROQ_API_KEY"):
        try:
            if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
                os.environ["GROQ_API_KEY"] = str(st.secrets["GROQ_API_KEY"])
        except Exception:
            pass

    if not os.environ.get("GROQ_API_KEY") and get_settings().resolve_llm_provider() == "groq":
        st.warning("`GROQ_API_KEY` is not set. Add it to `.env` or environment variables to enable generation.")

    get_settings().ensure_directories()
    _ensure_user_signed_in()

    container = get_service_container(_env_fingerprint())
    cm = _get_cookie_manager()
    if st.session_state.get("is_admin"):
        render_admin_panel(container, cm)
    else:
        render_student_panel(container, cm)
