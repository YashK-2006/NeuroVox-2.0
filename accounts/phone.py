"""Twilio Verify is the sole authority for a code. PostgreSQL limits and revokes sessions."""

import hashlib
import re
import secrets
import time
from pathlib import Path
from uuid import uuid4

import httpx
import phonenumbers
import streamlit as st

from .store import Denied

MOBILE = "urn:neurovox:mobile"
HERE = Path(__file__).parent
PHONE_KEYS = ("api_key_sid", "api_key_secret", "service_sid", "admin_service_sid")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest() if value else ""


def ready(cfg, mode):
    service = cfg.get("admin_service_sid" if mode == "admin" else "service_sid", "")
    return bool(
        re.fullmatch(r"VA[0-9a-fA-F]{32}", service)
        and re.fullmatch(r"SK[0-9a-fA-F]{32}", cfg.get("api_key_sid", ""))
        and cfg.get("api_key_secret")
        and (mode != "admin" or service != cfg.get("service_sid"))
    )


def api(cfg, mode, endpoint, fields):
    sid = cfg["admin_service_sid" if mode == "admin" else "service_sid"]
    try:
        response = httpx.post(
            f"https://verify.twilio.com/v2/Services/{sid}/{endpoint}",
            data=fields,
            auth=(cfg["api_key_sid"], cfg["api_key_secret"]),
            timeout=10,
            follow_redirects=False,
        )
        if response.is_success:
            return response.json()
    except (httpx.HTTPError, ValueError):
        pass
    return {}


def number(raw, region):
    try:
        n = phonenumbers.parse(raw, region)
        if phonenumbers.is_valid_number(n):
            return phonenumbers.format_number(n, phonenumbers.PhoneNumberFormat.E164)
    except phonenumbers.NumberParseException:
        pass
    raise Denied("Enter a valid mobile number with its country code.")


def bridge():
    # Only the mobile bearer is stored in tab-scoped storage. Administrator proof stays server-side.
    widget = st.components.v2.component(
        "nv_session_bridge",
        html="<span></span>",
        js="""
    export default function(c){
      const k="nv.mobile.v1", cmd=c.data;
      try {
        if(cmd.adminEntry && cmd.restore) sessionStorage.setItem("nv.staff.return","1");
        if(!cmd.restore && sessionStorage.getItem("nv.staff.return")){
          sessionStorage.removeItem("nv.staff.return");
          c.setTriggerValue("staffReturn",true);
        }
        if(cmd.clear) sessionStorage.removeItem(k);
        else if(cmd.issue) sessionStorage.setItem(k,cmd.issue);
        else if(cmd.restore && !c.parentElement.dataset.restored){
          c.parentElement.dataset.restored="1";
          const t=sessionStorage.getItem(k); if(t) c.setTriggerValue("restore",t);
        }
      } catch(e) { /* Browser storage is optional; the current server session still works. */ }
    }""",
    )
    state = st.session_state

    def restore():
        v = state["nv_bridge"].restore
        if (
            isinstance(v, str)
            and re.fullmatch(r"[A-Za-z0-9_-]{43}", v)
            and not state.get("mobile_token")
        ):
            state.mobile_token = v

    widget(
        key="nv_bridge",
        data={
            "adminEntry": st.query_params.get("page")
            in ("admin", "admin-login", "inspect"),
            "clear": bool(state.get("clear_mobile")),
            "issue": state.get("mobile_token", ""),
            "restore": not getattr(st.user, "is_logged_in", False),
        },
        on_restore_change=restore,
        on_staffReturn_change=lambda: st.query_params.update({"page": "admin-login"}),
    )


def form(store, mode):
    state = st.session_state
    cfg = store.sms
    supported = ready(cfg, mode) and bool(store.cfg.get("dsn"))
    item = state.get("challenge_" + mode)
    if item and time.time() - item["at"] >= 300:
        state.pop("challenge_" + mode, None)
        item = None
        st.info("Your code expired. Request a new one.")
    if not supported:
        st.info("Text verification is temporarily unavailable.")
    if mode != "admin" and not item:
        regions = ["IN"] + sorted(phonenumbers.SUPPORTED_REGIONS - {"IN"})
        region = st.selectbox(
            "Country or region",
            regions,
            format_func=lambda r: f"{r}  (+{phonenumbers.country_code_for_region(r)})",
            key="region_" + mode,
        )
        raw = st.text_input("Mobile number", max_chars=24, key="number_" + mode)
    if not item:
        if st.button("Send OTP", disabled=not supported, key="send_" + mode):
            dest = None if mode == "admin" else number(raw, region)
            challenge = uuid4()
            client = digest(str(st.context.ip_address or "shared"))
            with store.tx() as db:
                dest = db.execute(
                    "SELECT nv.begin_sms(%s,%s,%s,%s) AS dest",
                    (challenge, mode, dest, client),
                ).fetchone()["dest"]
            if not dest:
                raise Denied(
                    "A code could not be sent. Check your access or try again later."
                )
            with st.spinner("Requesting a verification code…"):
                reply = api(cfg, mode, "Verifications", {"To": dest, "Channel": "sms"})
            if reply.get("status") != "pending" or not re.fullmatch(
                r"VE[0-9a-fA-F]{32}", reply.get("sid", "")
            ):
                raise Denied(
                    "The SMS service could not send this code. Please try again later."
                )
            state["challenge_" + mode] = {
                "id": challenge,
                "sid": reply["sid"],
                "at": time.time(),
            }
            st.rerun()
        return
    st.caption(
        "Enter the six digits from the text message. The code expires after five minutes."
    )
    code_widget = st.components.v2.component(
        "nv_digits",
        html='<form aria-label="SMS verification"></form>',
        js=(HERE / "digits.js").read_text(),
    )
    value = code_widget(
        key="digits_" + str(item["id"]),
        data={"resend": int(item["at"] * 1000) + 60000},
        on_code_change=lambda: None,
        on_resend_change=lambda: None,
    )
    if value.resend and time.time() - item["at"] >= 60:
        state.pop("challenge_" + mode, None)
        st.rerun()
    if st.button(
        "Change mobile number" if mode != "admin" else "Cancel verification",
        key="change_" + mode,
    ):
        state.pop("challenge_" + mode, None)
        st.rerun()
    code = value.code
    if not isinstance(code, str) or not re.fullmatch(r"[0-9]{6}", code):
        return
    with store.tx() as db:
        allowed = db.execute(
            "SELECT nv.try_sms(%s,%s) AS ok", (item["id"], mode)
        ).fetchone()["ok"]
    if not allowed:
        state.pop("challenge_" + mode, None)
        raise Denied("This verification has ended. Request a new code.")
    with st.spinner("Verifying…"):
        response = api(
            cfg,
            mode,
            "VerificationCheck",
            {"VerificationSid": item["sid"], "Code": code},
        )
    if response.get("status") != "approved" or response.get("sid") != item["sid"]:
        if mode == "admin":
            with store.tx() as db:
                db.execute("SELECT nv.event('admin_login',NULL,'denied')")
        raise Denied("The code was incorrect or expired.")
    token = secrets.token_urlsafe(32)
    with store.tx() as db:
        ok = db.execute(
            "SELECT nv.finish_sms(%s,%s,%s)", (item["id"], mode, digest(token))
        ).fetchone()["finish_sms"]
    state.pop("challenge_" + mode, None)
    if not ok:
        raise Denied(
            "Verification could not be completed for this account. Existing accounts must be managed separately."
        )
    if mode == "mobile":
        state.clear()
        state.mobile_token = token
        st.query_params["page"] = "signup"
    elif mode == "admin":
        state.mfa_token = token
        st.query_params["page"] = "admin"
    else:
        st.success("Mobile sign-in linked to your profile.")
        return
    st.rerun()
