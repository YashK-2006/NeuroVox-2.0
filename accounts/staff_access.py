"""Exclusive staff authentication. All privileged decisions are rechecked in PostgreSQL."""

import base64
import hashlib
import hmac
import secrets
import time
from pathlib import Path

import pyotp
import streamlit as st
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

EMAIL = "major.parkinsons@gmail.com"
ISSUER = "urn:neurovox:staff"
HASHER = PasswordHasher()
INVALID = "Access could not be verified. Check your details or try again later."


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest() if value else ""


def password_matches(verifier, password):
    try:
        return HASHER.verify(verifier, password)
    except (VerificationError, InvalidHashError):
        return False


def seed(cfg):
    raw = cfg.get("totp_secret", "").strip().upper()
    try:
        return raw if len(base64.b32decode(raw)) >= 20 else None
    except (ValueError, TypeError):
        return None


def finish(store, proof, code, new_password):
    token = secrets.token_urlsafe(32)
    with store.tx() as db:
        row = db.execute("SELECT * FROM nv.console_challenge()").fetchone()
        if not row or row["delay"]:
            return False
        now = int(time.time())
        otp = pyotp.TOTP(seed(store.staff_cfg))
        tick = (
            next(
                (
                    t
                    for t in range(now // 30 - 1, now // 30 + 2)
                    if hmac.compare_digest(otp.at(t * 30), code)
                ),
                None,
            )
            if code.isascii() and code.isdigit() and len(code) == 6
            else None
        )
        valid = (
            proof["until"] > now
            and proof["version"] == digest(row["verifier"])
            and tick is not None
        )
        replacement = None
        if row["temporary"]:
            valid = (
                valid
                and 15 <= len(new_password) <= 128
                and not password_matches(row["verifier"], new_password)
            )
            if valid:
                replacement = HASHER.hash(new_password)
        ok = db.execute(
            "SELECT nv.console_result(%s,%s,%s,%s) AS ok",
            (valid, tick, digest(token), replacement),
        ).fetchone()["ok"]
    if ok:
        st.session_state.staff_session = token
        st.session_state.staff_until = now + 1200
    return ok


def login(store, available):
    with st.container(key="staff_login"):
        st.caption("NEUROVOX ADMIN  /  RESTRICTED ACCESS")
        proof = st.session_state.get("staff_challenge")
        if proof and proof["until"] <= time.time():
            st.session_state.pop("staff_challenge", None)
            proof = None
        st.title("Administrator sign-in", anchor=False)
        st.caption(
            "Credentials   →   Verification"
            if not proof
            else "Credentials verified   →   Verification"
        )
        ready = bool(available and seed(store.staff_cfg))
        if not proof:
            with st.form("staff_credentials", clear_on_submit=True):
                email = st.text_input(
                    "Administrator email", autocomplete="username", max_chars=254
                )
                pw = st.text_input(
                    "Application password",
                    type="password",
                    autocomplete="current-password",
                    max_chars=128,
                )
                submit = st.form_submit_button(
                    "Continue to verification",
                    disabled=not ready,
                    type="primary",
                    width="stretch",
                )
            if submit and ready:
                with store.tx() as db:
                    row = db.execute("SELECT * FROM nv.console_challenge()").fetchone()
                    valid = bool(
                        row
                        and not row["delay"]
                        and password_matches(row["verifier"], pw)
                        and email.strip().lower() == EMAIL
                    )
                    if row and not valid:
                        db.execute("SELECT nv.console_result(false,NULL,NULL,NULL)")
                if valid:
                    st.session_state.staff_challenge = {
                        "until": time.time() + 180,
                        "version": digest(row["verifier"]),
                        "temporary": row["temporary"],
                    }
                    st.rerun()
                st.error(
                    INVALID
                    if not row or not row["delay"]
                    else f"Please retry in {row['delay']} seconds."
                )
        else:
            replacement = ""
            if proof["temporary"]:
                replacement = st.text_input(
                    "Choose a new application password (at least 15 characters)",
                    type="password",
                    autocomplete="new-password",
                    max_chars=128,
                    key="staff_rotation_input",
                )
            digit_fields = "".join(
                f'<input type="text" aria-label="Digit {i + 1} of 6" inputmode="numeric" autocomplete="{"one-time-code" if i == 0 else "off"}">'
                for i in range(6)
            )
            factor = st.components.v2.component(
                "nv_authenticator",
                html="<fieldset><legend>Six-digit authenticator code</legend>"
                + digit_fields
                + '<output aria-live="polite"></output></fieldset>',
                css="fieldset{border:0;padding:0;color:#ecf7f4}legend,output{display:block;margin:.5rem 0;font:1rem system-ui}input{font:1.4rem monospace;text-align:center;width:min(11vw,42px);height:46px;margin-right:3px;border-radius:6px;border:1px solid #94c8c9;background:#19353e;color:white}input:focus-visible{outline:3px solid #8ce3dc}",
                js=Path(__file__).with_name("authenticator.js").read_text(),
            )
            if proof["temporary"] and len(replacement) < 15:
                st.caption("Enter your new password and press Enter to continue.")
                code = None
            else:
                code = factor(key="staff_totp", on_code_change=lambda: None).code
            if code and ready:
                if finish(store, proof, code, replacement):
                    st.session_state.pop("staff_challenge", None)
                    st.query_params["page"] = "admin"
                    st.rerun()
                st.error(INVALID)
            if st.button("Start again"):
                st.session_state.pop("staff_challenge", None)
                st.rerun()
        if not ready:
            st.info("Staff access is awaiting secure provisioning.")
