"""Google gateway for the session-only Voice Lab."""

from pathlib import Path

import streamlit as st


def signin_panel(auth_ready):
    st.html("<style>" + Path(__file__).with_name("gateway.css").read_text() + "</style>")
    with st.container(key="voice_gateway"):
        st.html('<strong class="gateway-brand">NeuroVox</strong>')
        st.html('<h1 class="gateway-title">A closer look<br>at your voice.</h1>')
        with st.container(key="gateway_action"):
            st.write("Sign in to record your voice and explore its acoustic measurements.")
            if st.button("Continue with Google", key="google_login", disabled=not auth_ready):
                st.login()
            if not auth_ready:
                st.caption("Google sign-in is temporarily unavailable.")
