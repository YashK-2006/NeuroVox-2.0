"""NeuroVox 2.0 · local acoustic analysis workspace."""

import base64
import binascii
import os
import uuid
from pathlib import Path

import parselmouth
import streamlit as st

from phase9.acoustics import MAX_BYTES, SETTINGS, Retake, decode, measure, prepare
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
</style>""")
workspace = st.components.v2.component(
    "neurovox_workspace",
    html=(UI / "workspace.html").read_text()
    .replace("<!-- PROJECT STORY -->", (UI / "home.html").read_text())
    .replace("<!-- PASSAGE GUIDE -->", (UI / "passage_guide.html").read_text())
    .replace("<!-- MODEL PANEL -->", (UI / "figshare_panel.html").read_text()),
    css=(UI / "workspace.css").read_text() + (UI / "editorial.css").read_text() + (UI / "journey.css").read_text(),
    js=(UI / "journey.js").read_text() + "\n" + (UI / "workspace.js").read_text(),
)


def handle_audio():
    action = st.session_state["workspace"].action
    if not isinstance(action, dict):
        return
    op, token = action.get("op"), str(action.get("token", ""))[:100]
    try:
        token = str(uuid.UUID(token))
    except ValueError:
        return
    if op in ("load", "clear"):
        st.session_state.pop("audio_sample", None)
        st.session_state.view = {"token": token, "status": "waiting"}
    view = st.session_state.get("view", {})
    if view.get("token") != token:
        return
    try:
        if op == "load":
            passage = action.get("task") == "passage"
            limit = 40 * 2**20 if passage else MAX_BYTES
            payload = action.get("wav", "")
            if not isinstance(payload, str) or len(payload) > 4 * (
                (limit + 2) // 3
            ):
                raise Retake(f"Choose a WAV file under {limit // 2**20} MiB.")
            blob = base64.b64decode(payload, validate=True)
            sample = decode(blob, max_seconds=300, max_bytes=limit) if passage else decode(blob)
            view.update(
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
                    view["trace_note"] = "A voiced inspection excerpt could not be measured."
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
            result["screening"] = classify(result)
            try:
                result["bigvsan"] = classify_bigvsan(sample)
            except (Retake, parselmouth.PraatError):
                result["bigvsan"] = {"status": "insufficient", "reason": "The short-window acoustic measurements could not be extracted."}
            view.update(result=result, status="complete")
    except (Retake, binascii.Error, parselmouth.PraatError) as exc:
        view.pop("result", None)
        view.update(
            status="retake",
            error=str(exc)
            if isinstance(exc, Retake)
            else "The sample could not be measured. Try recording again or upload a fresh PCM WAV.",
        )


try:
    motor_study = study_rows()
except (OSError, ValueError, KeyError, IndexError):
    motor_study = []

workspace(
    key="workspace",
    data={
        "view": st.session_state.get("view", {"status": "waiting", "token": ""}),
        "settings": SETTINGS,
        "study": motor_study,
        "screening": screening_tables(),
    },
    on_action_change=handle_audio,
)
