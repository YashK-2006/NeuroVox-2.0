"""Compatibility entry point for Streamlit processes updating an older checkout."""

from .google_gateway import render


def signin_panel(store=None, auth_ready=None, setup_pending=None):
    # Earlier releases called either (auth_ready) or (store, auth_ready, setup_pending).
    ready = store if auth_ready is None else auth_ready
    render(ready is True)
