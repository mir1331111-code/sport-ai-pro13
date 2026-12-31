"""Keep scheduled scans independent of any visitor's widgets or credentials."""
from contextlib import contextmanager
from contextvars import ContextVar

import streamlit as st

_worker = ContextVar("scheduled_scan", default=None)


def scheduled():
    return _worker.get() is not None


def state():
    worker = _worker.get()
    return worker if worker is not None else st.session_state


@contextmanager
def background(data, settings):
    token = _worker.set({"data": data, **settings})
    try:
        yield
    finally:
        _worker.reset(token)
