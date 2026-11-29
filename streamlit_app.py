"""NeuroVox 2.0 · local acoustic analysis workspace."""

import base64
import binascii
import json
import os
import uuid
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import parselmouth
import streamlit as st

from accounts import portal
from accounts.audio import limits, validated
from phase9.acoustics import SETTINGS, Retake, measure, prepare
from phase9.recording_trace import recording_trace
from phase9.study import screening_tables, study_rows
from screening.duevoci import analyze_passage
from screening.figshare_inference import classify, classify_bigvsan

if "PHASE8_UNLOCK" in os.environ:
    raise RuntimeError("Launch the app with PHASE8_UNLOCK unset.")
st.set_page_config(
    page_title="NeuroVox 2.0",
    layout="wide",
    initial_sidebar_state="collapsed",
)
UI = Path(__file__).parent / "phase9/ui"
st.html("""<style>
@font-face{font-family:Inter;src:url("app/static/neurovox/inter.woff2") format("woff2");font-weight:100 900;font-display:swap}
[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
[data-testid="stAppViewContainer"],.stApp{background:#f1f1f1;color-scheme:light}
[data-testid="stMainBlockContainer"]{width:100%;max-width:none;padding:0;}
.st-key-account_surface{max-width:62rem;margin:auto;padding:clamp(1rem,4vw,3.5rem);}
.st-key-account_bar{padding:.4rem clamp(1rem,3vw,3rem);background:#fff;border-bottom:1px solid #ddd}
.st-key-account_surface button:focus-visible{outline:3px solid #956111;outline-offset:3px}
/* The recording photograph is editorial. The form and its native OAuth button
   remain first in reading order at every viewport width. */
.st-key-account_surface:has(.st-key-signin_panel){max-width:74rem;padding:clamp(1rem,4vw,3.5rem);}
.st-key-signin_panel{
  position:relative;isolation:isolate;overflow:hidden;border-radius:1.5rem;
  border:1px solid #d9d6d1;background:#fff;color:#1f1f1f;
}
.st-key-signin_panel::after{
  content:"";position:absolute;inset:0 0 0 55%;z-index:-1;
  background:#c5b197 url("app/static/neurovox/mobile.webp") center/cover no-repeat;
}
.st-key-signin_content{width:55%;padding:clamp(1.5rem,4.5vw,4rem);gap:.85rem}
.st-key-signin_content h1{font-family:Inter,Arial,sans-serif;font-size:clamp(2.5rem,4.4vw,4rem);
  letter-spacing:-.06em;line-height:1.04;font-weight:600;text-wrap:balance}
.st-key-signin_content p{line-height:1.55}
.st-key-signin_content hr{margin:.75rem 0 .25rem;border-color:#dedbd6}
.st-key-google_login button{min-height:3.2rem;border-radius:2rem}
.st-key-signin_content a{color:#483a29;text-underline-offset:.18em}
@media(max-width:700px){
 .st-key-signin_content{width:100%;padding:1.5rem}
 .st-key-signin_panel::after{display:none}
}
</style>""")
workspace = st.components.v2.component(
    "neurovox_workspace",
    html=(UI / "workspace.html")
    .read_text()
    .replace("<!-- PROJECT STORY -->", (UI / "home.html").read_text())
    .replace("<!-- PASSAGE GUIDE -->", (UI / "passage_guide.html").read_text())
    .replace("<!-- MODEL PANEL -->", (UI / "figshare_panel.html").read_text()),
    css=(UI / "workspace.css").read_text()
    + (UI / "editorial.css").read_text()
    + (UI / "journey.css").read_text(),
    js=(UI / "journey.js").read_text() + "\n" + (UI / "workspace.js").read_text(),
)


def handle_audio():
    action = st.session_state["workspace"].action
    if not isinstance(action, dict):
        return
    op, token = action.get("op"), str(action.get("token", ""))[:100]
    if op == "open" and action.get("page") in ("save", "signin"):
        portal.go(action["page"])
        return
    try:
        store, _, missing, auth_ready = portal.context()
        if missing or not auth_ready:
            raise portal.Setup("Account setup is incomplete.")
        portal.current_account(store)
    except portal.ERRORS:
        portal.go("signin")
        return
    try:
        token = str(uuid.UUID(token))
    except ValueError:
        return
    if op in ("load", "clear"):
        st.session_state.pop("audio_sample", None)
        st.session_state.pop("save_take", None)
        st.session_state.view = {"token": token, "status": "waiting"}
    view = st.session_state.get("view", {})
    if view.get("token") != token:
        return
    try:
        if op == "load":
            passage = action.get("task") == "passage"
            limit, max_samples = limits(store.cfg, passage)
            payload = action.get("wav", "")
            if not isinstance(payload, str) or len(payload) > 4 * ((limit + 2) // 3):
                raise Retake(f"Choose a WAV file under {limit // 2**20} MiB.")
            blob = base64.b64decode(payload, validate=True)
            sample = validated(blob, passage, limit, max_samples)
            source = "microphone" if action.get("source") == "microphone" else "upload"
            st.session_state.save_take = {
                "token": token,
                "operation": uuid.uuid4(),
                "blob": blob,
                "source": source,
            }
            view.update(
                task="passage" if passage else "vowel",
                name=str(action.get("name", "Voice sample"))[:110],
                rate=sample.rate,
                duration=sample.duration,
                playback=base64.b64encode(sample.playback()).decode("ascii"),
            )
            bounds = None if passage else prepare(sample)
            if passage:
                try:
                    view["trace"] = recording_trace(sample, None, passage=True)
                except parselmouth.PraatError:
                    view["trace"] = None
                if not view["trace"]:
                    view["trace_note"] = (
                        "A voiced inspection excerpt could not be measured."
                    )
            else:
                view["trace"] = recording_trace(sample, bounds)
            st.session_state.audio_sample = (sample, bounds)
            view["status"] = "ready"
        elif op == "analyze" and st.session_state.get("audio_sample") is not None:
            sample, bounds = st.session_state.audio_sample
            if bounds is None:
                view.update(result=analyze_passage(sample), status="complete")
                return
            result = measure(sample, bounds)
            definitions = json.loads(
                (UI.parent / "measure_definitions.json").read_text()
            )
            for row in result["rows"]:
                row["definition"] = definitions[row["name"]]
            result["screening"] = classify(result)
            try:
                result["bigvsan"] = classify_bigvsan(sample)
            except (Retake, parselmouth.PraatError):
                result["bigvsan"] = {
                    "status": "insufficient",
                    "reason": "The short-window acoustic measurements could not be extracted.",
                }
            view.update(result=result, status="complete")
    except (Retake, binascii.Error, parselmouth.PraatError) as exc:
        view.pop("result", None)
        view.update(
            status="retake",
            error=str(exc)
            if isinstance(exc, Retake)
            else "The sample could not be measured. Try recording again or upload a fresh PCM WAV.",
        )

    except (OSError, ValueError):
        view.pop("result", None)
        view.update(
            status="error",
            error="The server could not complete processing with the installed extractor or model. Contact the operator or retry.",
        )

    finally:
        take = st.session_state.get("save_take")
        if (
            take
            and take["token"] == token
            and view["status"] in ("complete", "retake", "error")
        ):
            take["analyzed"] = datetime.now(UTC)
            trace = view.get("trace") or {}
            result = view.get("result", {})
            passage = view["task"] == "passage"
            files = (
                ["screening/duevoci.py", "reports/duevoci_three_cohort/DueVoci-v2.json"]
                if passage
                else [
                    "phase9/acoustics.py",
                    "phase9/vowel.py",
                    "shortvoice/acoustics.py",
                    "phase9/measure_definitions.json",
                    "phase9/vowel_model.json",
                    "screening/schema_v1.json",
                    "screening/figshare_model.json",
                    "screening/bigvsan_model.json",
                ]
            )
            settings = {
                "engine": parselmouth.__version__,
                "praat": parselmouth.PRAAT_VERSION,
                "implementation": {
                    f: sha256((UI.parents[1] / f).read_bytes()).hexdigest()
                    if (UI.parents[1] / f).is_file()
                    else None
                    for f in files
                },
            }
            if passage:
                settings.update(rate_hz=16000, notch_hz=result.get("notch_hz"))
            else:
                settings["extractor"] = SETTINGS
            take["snapshot"] = {
                "duration": view["duration"],
                "rate": view["rate"],
                "task": view["task"],
                "quality": "processing_error"
                if view["status"] == "error"
                else view["status"],
                "warning": view.get("error"),
                "result": result,
                "spec": "DueVoci-v2" if passage else "phase-09+sustained-a-1",
                "window_label": "Voiced inspection excerpt"
                if passage
                else "Selected segment",
                "bounds": [trace["first"], trace["last"]] if trace else None,
                "settings": settings,
            }
            if result:
                result["csv"] = portal.exported(take["snapshot"]).decode()


store, policy, missing, auth_ready = portal.context()
page = portal.page_name()
account = None
account_error = None
if store.identity and not missing:
    try:
        account = portal.account_state(store)
    except portal.ERRORS as exc:
        account_error = exc
if (
    store.identity
    and page == "home"
    and "page" not in st.query_params
    and not st.session_state.get("welcomed")
):
    st.session_state.welcomed = True
    page = "voice" if account and account["accepted"] else "signup"
    portal.go(page)
with st.container(key="account_bar", horizontal=True):
    portal.link("NeuroVox home", "home", key="nv_home")
    portal.menu(account)
access = bool(account and account["accepted"] and not missing)
if page != "home":
    with st.container(key="account_surface"):
        try:
            if account_error and page not in ("terms", "privacy"):
                raise account_error
            if (
                page == "voice"
                and store.identity
                and account
                and not account["accepted"]
            ):
                page = "signup"
            portal.route(store, policy, missing, page, account, auth_ready)
        except portal.ERRORS as exc:
            portal.failure(exc)
            st.stop()
    if page != "voice" or not access:
        st.stop()

try:
    motor_study = study_rows()
except (OSError, ValueError, KeyError, IndexError):
    motor_study = []

workspace(
    key="workspace",
    data={
        "view": st.session_state.get("view") if access else None,
        "access": access,
        "initialPage": page,
        "settings": SETTINGS,
        "study": motor_study,
        "screening": screening_tables(),
    },
    on_action_change=handle_audio,
)
