"""Administrator step-up and internal navigation after the Google callback."""

import hashlib
import secrets

import streamlit as st


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest() if value else ""


def verify(store):
    with st.form("staff_verification", clear_on_submit=True):
        code = st.text_input(
            "Single-use staff access code", type="password", max_chars=32
        )
        submit = st.form_submit_button("Verify staff access")
    if submit:
        token = secrets.token_urlsafe(32)
        with store.tx() as db:
            approved = db.execute(
                "SELECT nv.verify_staff(%s,%s) AS ok",
                (digest(code.strip()), digest(token)),
            ).fetchone()["ok"]
        if approved:
            st.session_state.mfa_token = token
            st.query_params["page"] = "admin"
            st.rerun()
        st.error(
            "Verification failed. Use an unused code. After repeated attempts, wait five minutes."
        )


def restore_destination():
    # The browser may request navigation only to these two named routes.
    # Both routes perform their own server-side authorization.
    destinations = {"admin-login", "history"}
    page = st.query_params.get("page", "")
    destination = "admin-login" if page in {"admin", "admin-login", "inspect"} else page
    widget = st.components.v2.component(
        "nv_login_destination",
        html="<span></span>",
        js="""
        export default function(c){
          try {
            sessionStorage.removeItem("nv.mobile.v1");
            const key="nv.google.destination";
            if(!c.data.signed){
              if(c.data.destination) sessionStorage.setItem(key,c.data.destination);
              else sessionStorage.removeItem(key);
            }else{
              const target=sessionStorage.getItem(key);
              sessionStorage.removeItem(key);
              if(target) c.setTriggerValue("destination",target);
            }
          } catch(e) {}
        }""",
    )

    def restore():
        target = st.session_state["nv_destination"].destination
        if isinstance(target, str) and target in destinations:
            st.query_params["page"] = target

    widget(
        key="nv_destination",
        data={
            "destination": destination if destination in destinations else "",
            "signed": getattr(st.user, "is_logged_in", False),
        },
        on_destination_change=restore,
    )
