"""Google gateway and explicitly scoped guest demo launch."""

import os
from pathlib import Path
from uuid import uuid4

import streamlit as st

from phase9.ui_shell import UI, shell

HERE = Path(__file__).parent


def handleGoogleSignIn():
    # TODO for a future Google Identity Services client: verify its ID token
    # server-side. The current deployment already uses Streamlit's OIDC handler.
    try:
        st.login()
    except Exception:
        st.session_state.gateway_failures = (
            st.session_state.get("gateway_failures", 0) + 1
        )


def start_demo():
    st.session_state.guest_demo = uuid4().hex
    st.query_params["page"] = "voice"


def render(auth_ready: bool):
    client_id = os.environ.get("GOOGLE_CLIENT_ID")
    if client_id and auth_ready:
        auth_ready = client_id == st.secrets["auth"]["client_id"]
    logo = (HERE.parents[1] / "static/neurovox/google-signin.svg").read_text()
    icon = logo[logo.index("<svg") :].replace(
        "<svg ", '<svg aria-hidden="true" focusable="false" ', 1
    )
    gateway = st.components.v2.component(
        "nv_instrument_gateway",
        html=shell(HERE.joinpath("gateway.html").read_text().replace("<!-- GOOGLE -->", icon), component=True),
        css=(UI / "tokens.css").read_text() + HERE.joinpath("gateway.css").read_text() + (UI / "shell.css").read_text(),
        js=HERE.joinpath("gateway.js").read_text(),
    )
    gateway(
        key="instrument_gateway",
        data={
            "ready": auth_ready,
            "failures": st.session_state.get("gateway_failures", 0),
        },
        on_login_change=handleGoogleSignIn if auth_ready else None,
        on_demo_change=start_demo,
    )
