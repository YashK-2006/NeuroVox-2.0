"""Temporary workspace for verified visitors while durable enrollment is closed."""

import streamlit as st

from . import portal

TERMS_VERSION = "session-1"
TERMS = (
    "Use your own voice. NeuroVox processes your profile, audio and acoustic measurements "
    "on the server for this browser session. This mode creates no saved patient record or "
    "recording history. Signing out clears the session. You can download measurements "
    "to your own device. Research classifications can be wrong and cannot diagnose or "
    "rule out Parkinson’s disease."
)


def available(store, missing):
    if not store.identity or not missing or any(not key.startswith("policy.") for key in missing):
        return False
    with store.tx() as db:
        if db.execute("SELECT 1 FROM nv.policy WHERE current").fetchone():
            return False
        # Existing accounts must use their enrollment and account-management flow.
        if store.account(db, required=False):
            return False
        portal.apply_lab_settings(store, db)
    return True


def ready():
    return st.session_state.get("visit_terms_version") == TERMS_VERSION and bool(
        st.session_state.get("visit_profile")
    )


def onboarding(store):
    if st.session_state.get("visit_terms_version") != TERMS_VERSION:
        st.title("Welcome to NeuroVox", anchor=False)
        st.subheader("Terms for this session")
        st.write(TERMS)
        with st.form("visit_terms_" + TERMS_VERSION):
            agree = st.checkbox("I agree to these Terms & Conditions.")
            if st.form_submit_button("Continue to profile"):
                if agree:
                    st.session_state.visit_terms_version = TERMS_VERSION
                    st.rerun()
                else:
                    st.error("Please check the box to continue.")
    else:
        st.title("Your profile", anchor=False)
        st.caption("These details are used only for this session.")
        profile = st.session_state.get("visit_profile", {})
        with st.form("visit_profile_form"):
            name = st.text_input("Name", value=profile.get("name", store.identity.get("name", "")), max_chars=100)
            age = st.number_input("Age (optional)", min_value=1, max_value=120, value=profile.get("age"), step=1)
            if st.form_submit_button("Open Voice Lab"):
                if name.strip():
                    st.session_state.visit_profile = {"name": name.strip(), "age": age}
                    portal.go("voice")
                    st.rerun()
                else:
                    st.error("Enter the name you want to use for this session.")
    st.button("Sign out", on_click=portal.signout)
