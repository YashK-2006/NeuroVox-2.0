"""Native account pages. Private bytes travel through the authorized session websocket."""

import base64
import csv
import time
from io import BytesIO, StringIO
from pathlib import Path
from uuid import UUID

import numpy as np
import soundfile as sf
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from psycopg import Error as DatabaseError

from .policy import DISCLOSURE, documents
from .store import Denied, Setup, Store

GOOGLE = "https://accounts.google.com"
DISCOVERY = GOOGLE + "/.well-known/openid-configuration"
REQUIRED = {
    "auth": (
        "redirect_uri",
        "cookie_secret",
        "client_id",
        "client_secret",
        "server_metadata_url",
    ),
    "records": (
        "dsn",
        "region",
        "bucket",
        "bucket_owner",
        "iam_arn",
        "access_key_id",
        "secret_access_key",
    ),
}
ERRORS = (Setup, Denied, DatabaseError, BotoCoreError, ClientError)
PAGES = {
    "home",
    "voice",
    "signin",
    "signup",
    "profile",
    "history",
    "admin",
    "detail",
    "inspect",
    "save",
    "terms",
    "privacy",
    "compare",
}


def failure(exc):
    st.error(
        str(exc)
        if isinstance(exc, (Setup, Denied))
        else "The account database or private audio store could not complete this request. Please retry. The operator can check connectivity, permissions and migrations."
    )


def context():
    try:
        cfg = st.secrets.to_dict()
    except FileNotFoundError:
        cfg = {}
    policy, missing = documents(cfg.get("policy", {}))
    auth = cfg.get("auth", {})
    records = cfg.get("records", {})
    missing.extend(f"records.{k}" for k in REQUIRED["records"] if not records.get(k))
    auth_ready = all(auth.get(k) for k in REQUIRED["auth"]) and (
        auth.get("server_metadata_url") == DISCOVERY
        and not auth.get("expose_tokens")
        and not st.get_option("server.trustedUserHeaders")
    )
    for key in ("max_audio_mib", "max_decoded_samples"):
        if key in cfg.get("records", {}):
            value = cfg["records"][key]
            if type(value) is not int or value < 1:
                missing.append("records." + key + " (use a positive integer)")
    ident = None
    if getattr(st.user, "is_logged_in", False) and auth_ready:
        claims = st.user.to_dict()
        if (
            claims.get("iss") not in (GOOGLE, "accounts.google.com")
            or not claims.get("sub")
            or claims.get("aud") != auth.get("client_id")
            or claims.get("email_verified") is not True
            or not claims.get("email")
            or float(claims.get("exp", 0)) <= time.time()
        ):
            st.session_state.clear()
            st.logout()
            st.stop()
        ident = {
            "iss": GOOGLE,
            "sub": str(claims["sub"]),
            "email": claims["email"],
            "name": claims.get("name", ""),
        }
    key = ident["sub"] if ident else ""
    if st.session_state.get("principal", key) != key:
        st.session_state.clear()
    st.session_state.principal = key
    store = Store(cfg.get("records", {}), ident, policy["digest"])
    return store, policy, missing, auth_ready


def go(page, rid=None):
    st.session_state.portal = page if page in PAGES else "home"
    if rid is not None:
        st.session_state.selected = str(rid)
    st.query_params.clear()
    st.query_params["page"] = st.session_state.portal
    if rid is not None:
        st.query_params["id"] = str(rid)


def link(label, page, rid=None, key=None):
    if st.button(label, key=key, use_container_width=False):
        go(page, rid)
        st.rerun()


def signout():
    st.session_state.clear()
    st.query_params.clear()
    st.logout()


def account_state(store):
    with store.tx() as db:
        return store.account(db, required=False)


def current_account(store):
    with store.tx() as db:
        store._current(db)
        a = store.account(db)
        if not a["accepted"]:
            raise Denied("Review and accept the updated terms first.")
        return a


def page_name():
    page = st.query_params.get("page", st.session_state.get("portal", "home"))
    return page if page in PAGES else "home"


def menu(account):
    with st.popover("Account"):
        if account:
            link("Voice Lab", "voice", key="menu_lab")
            link("My recordings", "history", key="menu_history")
            link("Compare two takes", "compare", key="menu_compare")
            link("Profile", "profile", key="menu_profile")
            if account["admin"]:
                link("Admin library", "admin", key="menu_admin")
        if getattr(st.user, "is_logged_in", False):
            st.button("Sign out", on_click=signout, key="menu_out")
        else:
            link("Continue with Google", "signin", key="menu_in")
        link("Terms & Conditions", "terms", key="menu_terms")
        link("Privacy & Recordings", "privacy", key="menu_privacy")


def consent(store, policy):
    st.title("Review your recording access")
    st.write(
        "Your Google identity is verified. Review the terms before creating or updating your NeuroVox profile."
    )
    policy_docs(policy)
    with st.form("consent_" + policy["digest"]):
        st.write(DISCLOSURE)
        accepted = st.checkbox(
            "I accept the Terms & Conditions and Privacy & Recordings, version "
            + policy["version"]
        )
        submit = st.form_submit_button("Accept and create profile")
    if submit:
        store.accept(policy["digest"], accepted)
        go("voice")
        st.rerun()
    st.button("Decline and sign out", on_click=signout)


def policy_docs(policy):
    st.markdown(
        "[Terms & Conditions](?page=terms) · [Privacy & Recordings](?page=privacy)"
    )
    for name in ("terms", "privacy"):
        with st.expander("Read " + name):
            st.markdown(policy[name])


def save_form(store, policy):
    current_account(store)
    take = st.session_state.get("save_take")
    view = st.session_state.get("view", {})
    if (
        not take
        or take["token"] != view.get("token")
        or view.get("status") not in ("complete", "retake", "error")
    ):
        st.info("Analyze a recording in Voice Lab first.")
        link("Open Voice Lab", "voice")
        return
    st.title("Save to My Recordings")
    st.write(f"{view['duration']:.2f} seconds · {view['rate']} Hz · {take['source']}")
    st.write(
        "Save the original WAV, quality outcome, processing settings and available measurements and model results."
    )
    snap = take.get("snapshot")
    if not snap:
        st.info("Finish the analysis first.")
        return
    with st.form("save_" + take["token"] + policy["digest"]):
        name = st.text_input(
            "Recording title",
            value="Voice take " + take["analyzed"].strftime("%Y-%m-%d %H:%M UTC"),
            max_chars=160,
        )
        st.write(DISCLOSURE)
        agree = st.checkbox("Save this take with administrator access")
        submit = st.form_submit_button("Save recording")
    if submit:
        rid = store.save(
            take["operation"],
            name,
            take["blob"],
            snap,
            take["source"],
            take["analyzed"],
            agree,
        )
        for key in ("save_take", "view", "audio_sample"):
            st.session_state.pop(key, None)
        st.session_state.saved_notice = True
        go("detail", rid)
        st.rerun()
    link("Return to Voice Lab", "voice")


def library(store, admin=False, compare=False):
    st.title(
        "Administrator recording library"
        if admin
        else "Compare two takes"
        if compare
        else "My Recordings"
    )
    recovery = False
    if not admin and not compare:
        recovery = st.toggle("Manage incomplete saves and deletions")
    with st.form("filters_" + str(admin) + str(compare)):
        query = st.text_input(
            "Find by title or account email" if admin else "Find by title"
        )
        cols = st.columns(2)
        start = cols[0].date_input("Saved from (UTC)", None)
        end = cols[1].date_input("Saved through (UTC)", None)
        status = st.selectbox(
            "Analysis status", ["All", "complete", "retake", "processing_error"]
        )
        applied = st.form_submit_button("Apply filters")
    key = "offset_" + str(admin) + str(compare) + str(recovery)
    if applied:
        st.session_state[key] = 0
    page = st.session_state.get(key, 0)
    rows = store.listing(
        admin, query, start, end, None if status == "All" else status, page, recovery
    )
    if not rows:
        st.info(
            "No saved recordings match this view."
            if page or query or start or end or status != "All"
            else "No incomplete saves or deletions."
            if recovery
            else "No saved recordings yet."
        )
        if not admin:
            link("Open Voice Lab", "voice")
    for row in rows[:20]:
        rid = row["id"]
        with st.container(border=True):
            st.text(row["title"])
            st.caption(
                f"{row['saved']:%Y-%m-%d %H:%M %Z} · {row['duration']:.2f} s · {row['quality']} · {row['state']}"
            )
            if admin:
                st.text(row["email"])
            if row["state"] == "ready":
                if compare:
                    for slot, col in zip(("first", "second"), st.columns(2)):
                        if col.button("Use as " + slot, key=slot + str(rid)):
                            st.session_state[slot] = rid
                else:
                    link(
                        "Inspect" if admin else "Open recording",
                        "inspect" if admin else "detail",
                        rid,
                        key="open" + str(rid),
                    )
            elif not admin and st.button(
                "Confirm removal of incomplete take", key="retry" + str(rid)
            ):
                store.delete(rid)
                st.rerun()
    prev, nxt = st.columns(2)
    if prev.button("Previous page", disabled=page == 0):
        st.session_state[key] = page - 1
        st.rerun()
    if nxt.button("Next page", disabled=len(rows) <= 20):
        st.session_state[key] = page + 1
        st.rerun()
    if compare:
        pair = [st.session_state.get(k) for k in ("first", "second")]
        if all(pair) and pair[0] != pair[1]:
            compare_rows(*(store.detail(i) for i in pair))
        else:
            st.caption("Choose two different saved recordings.")


def compare_rows(a, b):
    left, right = a["snapshot"], b["snapshot"]
    st.subheader("Measurement comparison")
    st.text(f"A: {a['title']} ({a['saved']:%Y-%m-%d %H:%M UTC}, {a['duration']:.2f} s)")
    st.text(f"B: {b['title']} ({b['saved']:%Y-%m-%d %H:%M UTC}, {b['duration']:.2f} s)")
    series = [
        {r["name"]: r for r in s["result"].get("rows", [])} for s in (left, right)
    ]
    rows = []
    for name in sorted(series[0].keys() | series[1].keys()):
        x, y = [m.get(name, {}) for m in series]
        v, w = x.get("value"), y.get("value")
        compatible = (
            left["spec"] == right["spec"]
            and left["settings"] == right["settings"]
            and x.get("unit") == y.get("unit")
            and x.get("definition") == y.get("definition")
        )
        rows.append(
            {
                "Measurement": name,
                "A": v,
                "A unit": x.get("unit"),
                "B": w,
                "B unit": y.get("unit"),
                "B minus A": w - v if compatible and None not in (v, w) else None,
            }
        )
    if rows:
        st.table(rows)
    st.caption(
        "A blank difference means the measurement is missing or the definitions, units or settings differ."
    )


def exported(snap):
    result = snap["result"]
    common = (
        ["notch_hz", "wav_sha256"]
        if snap["task"] == "passage"
        else [
            "start",
            "end",
            "sample_rate",
            "start_sample",
            "end_sample",
            "wav_sha256",
            "parselmouth_version",
            "praat_version",
            "extraction_spec",
            "pitch_floor",
            "pitch_ceiling",
        ]
    )
    labels = (
        ["model", "notch_hz", "wav_sha256"]
        if snap["task"] == "passage"
        else [
            "segment_start_s",
            "segment_end_s",
            "sample_rate_hz",
            "start_sample",
            "end_sample",
            "wav_sha256",
            "parselmouth_version",
            "praat_version",
            "extraction_spec",
            "pitch_floor_hz",
            "pitch_ceiling_hz",
        ]
    )
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow(["measurement", "value", "unit", *labels])
    extras = ["DueVoci-v2"] if snap["task"] == "passage" else []
    for r in result.get("rows", []):
        writer.writerow(
            [
                r["name"],
                r["value"] if r["value"] is not None else "Unavailable",
                r["unit"],
                *extras,
                *(result.get(k) for k in common),
            ]
        )
    return buf.getvalue().encode()


def detail(store, admin):
    raw = st.query_params.get("id", st.session_state.get("selected", ""))
    try:
        rid = UUID(str(raw))
    except ValueError:
        raise Denied("Choose a saved recording from the library.")
    row = store.detail(rid, admin)
    snap = row["snapshot"]
    st.title("Saved recording")
    st.text(row["title"])
    if st.session_state.pop("saved_notice", False):
        st.success("Recording saved.")
    st.caption(
        f"{row['saved']:%Y-%m-%d %H:%M UTC} · {row['duration']:.2f} s · {row['source']} · {snap['spec']}"
    )
    if snap["warning"]:
        st.warning(snap["warning"])
    if snap.get("bounds"):
        i, j = snap["bounds"]
        st.write(
            f"{snap['window_label']}: {i / row['rate']:.3f}–{j / row['rate']:.3f} s · samples [{i}, {j})"
        )
    if snap["result"].get("rows"):
        st.table(snap["result"]["rows"])
    with st.expander("Stored processing details and research outputs"):
        st.json(
            {
                "quality": snap["quality"],
                "settings": snap["settings"],
                "result": {k: v for k, v in snap["result"].items() if k != "csv"},
            }
        )
    if st.button("Load private playback", key="play" + str(rid)):
        row, blob = store.detail(rid, admin, playback=True)
        render_media(blob, snap)
    if not admin:
        if snap["result"].get("csv") and st.button("Prepare measurement CSV"):
            current = store.detail(rid)
            private_component("export", {"csv": current["snapshot"]["result"]["csv"]})
        with st.form("rename" + str(rid)):
            name = st.text_input("Recording title", value=row["title"], max_chars=160)
            if st.form_submit_button("Rename recording"):
                store.rename(rid, name)
                st.rerun()
        with st.expander("Delete this recording"):
            confirmed = st.checkbox(
                "Permanently delete the recording shown above", key="confirm" + str(rid)
            )
            if st.button("Delete recording", disabled=not confirmed) and confirmed:
                store.delete(rid)
                go("history")
                st.rerun()
    link("Back to library", "admin" if admin else "history")


def private_component(kind, data):
    js = (Path(__file__).with_name("private_media.js")).read_text()
    component = st.components.v2.component(
        "nv_private_media", html='<div class="saved-media"></div>', js=js
    )
    component(key="private_" + kind, data=data)


def render_media(blob, snap):
    raw, rate = sf.read(BytesIO(blob), always_2d=True)
    mono = raw.mean(axis=1)

    def wav(x):
        f = BytesIO()
        sf.write(f, x, rate, format="WAV", subtype="PCM_16")
        return base64.b64encode(f.getvalue()).decode()

    chunks = np.array_split(mono, min(len(mono), 800))
    data = {
        "full": wav(mono),
        "peaks": [[float(x.min()), float(x.max())] for x in chunks],
        "duration": len(mono) / rate,
        "label": snap.get("window_label", ""),
    }
    if snap.get("bounds"):
        i, j = snap["bounds"]
        data.update(segment=wav(mono[i:j]), window=[i / len(mono), j / len(mono)])
    private_component("audio", data)


def signin_panel(signed_in, auth_ready, setup_pending):
    with st.container(key="signin_panel"), st.container(key="signin_content"):
        if signed_in:
            st.title("You’re signed in", anchor=False)
            st.write(
                "Profiles and Voice Lab will open once recording storage and the privacy policy are ready."
            )
            link("Explore NeuroVox", "home")
            st.button("Sign out of NeuroVox", on_click=signout)
            return

        st.title("Sign in to NeuroVox", anchor=False)
        if auth_ready:
            if setup_pending:
                st.write(
                    "Google sign-in is available. Profiles and Voice Lab are still being set up."
                )
            else:
                st.write("Use your Google account to continue to Voice Lab.")
            if st.button(
                "Continue with Google",
                type="primary",
                key="google_login",
                width="stretch",
            ):
                st.login()
        else:
            st.write(
                "Google sign-in is temporarily unavailable. You can explore the recording guide and study results from Home."
            )
        st.divider()
        st.markdown("**Who can listen to my recordings?**")
        st.write(DISCLOSURE)
        st.markdown(
            "[Terms & Conditions](?page=terms) · [Privacy & Recordings](?page=privacy)"
        )


def route(store, policy, missing, page, account, auth_ready):
    if page in ("terms", "privacy"):
        st.markdown(policy[page])
        if missing and "[" in policy[page]:
            st.info("Operator details are pending configuration.")
        return
    if page == "home":
        return
    if not store.identity or missing:
        signin_panel(bool(store.identity), auth_ready, bool(missing))
        return
    if (
        page in ("signup", "signin")
        or not account
        or (page == "save" and not account["accepted"])
    ):
        if account and account["accepted"] and page == "signin":
            go("voice")
            st.rerun()
        consent(store, policy)
    elif page == "profile":
        st.title("Profile")
        st.text(store.identity["email"])
        st.text("Verified Google subject: " + store.identity["sub"])
        st.caption("Last accepted policy version: " + str(account["accepted_version"]))
        with st.form("profile"):
            name = st.text_input(
                "Display name", value=account["display_name"], max_chars=120
            )
            if st.form_submit_button("Save display name"):
                store.rename_profile(name)
                st.rerun()
        policy_docs(policy)
        link("Review current terms", "signup")
        st.button("Sign out of NeuroVox", on_click=signout)
    elif page == "save":
        save_form(store, policy)
    elif page in ("history", "admin", "compare"):
        if page == "admin" and not account["admin"]:
            raise Denied("Administrator access required.")
        library(store, page == "admin", page == "compare")
    elif page in ("detail", "inspect"):
        detail(store, page == "inspect")
    elif page == "voice":
        current_account(store)
