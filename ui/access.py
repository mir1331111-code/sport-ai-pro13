"""Single-owner Streamlit access. No default credentials or URL-based overrides."""
import hashlib
import hmac
import os
import secrets
import time

import streamlit as st

SETTING = "SPORTAI_ADMIN_PASSWORD"
TTL = 8 * 3600


def _password():
    value = os.getenv(SETTING)
    if value is None:
        try:
            value = st.secrets.get(SETTING)
        except (FileNotFoundError, KeyError):
            return None
    if isinstance(value, str) and len(value.strip()) >= 16 and value.strip() != "ВАШ_ЛИЧНЫЙ_ПАРОЛЬ":
        return value.encode()
    return None


@st.cache_resource
def _process_key():
    return secrets.token_bytes(32)


def _tag(password):
    return hmac.digest(_process_key(), password, hashlib.sha256)


def authorized():
    password = _password()
    return bool(password and time.monotonic() < st.session_state.get("_owner_until", 0)
                and hmac.compare_digest(st.session_state.get("_owner_tag", b""), _tag(password)))


def login():
    state = st.session_state
    if authorized():
        if st.sidebar.button("Выйти из управления"):
            state.clear()
            st.rerun()
        return True
    if "_owner_tag" in state:
        state.clear()
        st.rerun()
    password = _password()
    st.sidebar.caption("Sport AI · Только просмотр")
    st.space(60)  # Keep the first guest control below the fixed Streamlit toolbar.
    if password:
        with st.sidebar.form("owner_login", clear_on_submit=True):
            entered = st.text_input("Пароль администратора", type="password")
            if st.form_submit_button("Войти"):
                now = time.monotonic()
                if now < state.get("_retry_after", 0):
                    st.warning("Повторите попытку позже.")
                elif secrets.compare_digest(entered.encode(), password):
                    state.clear()
                    state["_owner_tag"] = _tag(password)
                    state["_owner_until"] = now + TTL
                    st.rerun()
                else:
                    state["_retry_after"] = now + 5
                    st.error("Неверный пароль.")
    else:
        st.sidebar.caption("Вход отключён. Владелец может настроить SPORTAI_ADMIN_PASSWORD в Secrets.")
    return False
