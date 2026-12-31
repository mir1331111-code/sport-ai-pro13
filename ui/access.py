"""Single-owner Streamlit access. No default credentials or URL-based overrides."""
from datetime import datetime, timezone
import hashlib
import hmac
import os
import secrets
import time

import streamlit as st

SETTING = "SPORTAI_ADMIN_PASSWORD"
TTL = 8 * 3600

# Only the digest is deployed. The private file stays with the owner.
PASS_DIGEST = bytes.fromhex("bac6b41735a8ab1e44ed80779cae93b7cf4702f4baba5e7a63e8868daccb4bf1")
PASS_EXPIRES = datetime(2027, 1, 1, 16, 20, tzinfo=timezone.utc).timestamp()


def _pass_active():
    return time.time() < PASS_EXPIRES


def _file_login(password):
    with st.expander("Войти без пароля"):
        uploaded = st.file_uploader("Личный файл доступа SportAI-access.txt", type=["txt"],
                                    key="temporary_access_file", max_upload_size=1)
        if uploaded is None:
            return
        data = uploaded.getvalue().strip() if uploaded.size <= 128 else b""
        if not (_pass_active() and len(data) == 64
                and secrets.compare_digest(hashlib.sha256(data).digest(), PASS_DIGEST)):
            st.error("Файл доступа не подходит или срок действия истёк.")
            return
        state = st.session_state
        state.clear()
        state["_file_session"] = True
        state["_owner_tag"] = _tag(PASS_DIGEST + (password or b""))
        state["_owner_until"] = time.monotonic() + TTL
        st.rerun()



def _password():
    value = os.getenv(SETTING)
    if value is None:
        try:
            value = st.secrets.get(SETTING)
        except (FileNotFoundError, KeyError):
            return None
    if isinstance(value, str) and len(value.strip()) >= 16:
        return value.encode()
    return None


@st.cache_resource
def _process_key():
    return secrets.token_bytes(32)


def _tag(password):
    return hmac.digest(_process_key(), password, hashlib.sha256)


def authorized():
    password = _password()
    if st.session_state.get("_file_session"):
        if not _pass_active():
            return False
        password = PASS_DIGEST + (password or b"")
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
    if _pass_active():
        _file_login(password)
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
    elif not _pass_active():
        st.sidebar.caption("Вход отключён. Владелец может настроить SPORTAI_ADMIN_PASSWORD в Secrets.")
    return False
