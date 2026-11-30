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


def return_to_staff():
    widget = st.components.v2.component(
        "nv_staff_return",
        html="<span></span>",
        js="""
    export default function(c){
      try {
        sessionStorage.removeItem("nv.mobile.v1");
        if(c.data.staff && !c.data.signed) sessionStorage.setItem("nv.staff.return","1");
        if(c.data.signed && sessionStorage.getItem("nv.staff.return")){
          sessionStorage.removeItem("nv.staff.return");
          c.setTriggerValue("staffReturn",true);
        }
      } catch(e) {}
    }""",
    )
    widget(
        key="nv_staff_return",
        data={
            "staff": st.query_params.get("page") in ("admin", "admin-login", "inspect"),
            "signed": getattr(st.user, "is_logged_in", False),
        },
        on_staffReturn_change=lambda: st.query_params.update({"page": "admin-login"}),
    )
