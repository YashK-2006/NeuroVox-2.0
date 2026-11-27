"""NeuroVox 2.0 · local acoustic analysis workspace."""

import base64
import binascii
import os
from pathlib import Path

import parselmouth
import streamlit as st

from phase9.acoustics import MAX_BYTES, SETTINGS, Retake, analyze, decode
from phase9.study import study_rows

if "PHASE8_UNLOCK" in os.environ:
    raise RuntimeError("Launch the app with PHASE8_UNLOCK unset.")
st.set_page_config(
    page_title="NeuroVox 2.0 · Voice Analysis",
    layout="wide",
    initial_sidebar_state="collapsed",
)
UI = Path(__file__).parent / "phase9/ui"
st.html("""<style>
[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
[data-testid="stAppViewContainer"],.stApp{background:radial-gradient(ellipse at 18% -5%,#292446 0,transparent 48%),radial-gradient(ellipse at 92% 16%,#162c46 0,transparent 45%),#090e1b;color-scheme:dark;}
[data-testid="stMainBlockContainer"]{width:100%;max-width:1330px;padding:0 clamp(16px,4.2vw,60px) 30px;box-sizing:border-box}
</style>""")
workspace = st.components.v2.component(
    "neurovox_workspace",
    html=(UI / "workspace.html").read_text(),
    css=(UI / "workspace.css").read_text(),
    js=(UI / "workspace.js").read_text(),
)


def handle_audio():
    action = st.session_state["workspace"].action
    if not isinstance(action, dict):
        return
    op, token = action.get("op"), str(action.get("token", ""))[:100]
    if op in ("load", "clear"):
        st.session_state.pop("audio_sample", None)
        st.session_state.view = {"token": token, "status": "waiting"}
    view = st.session_state.get("view", {})
    if view.get("token") != token:
        return
    try:
        if op == "load":
            payload = action.get("wav", "")
            if not isinstance(payload, str) or len(payload) > 4 * (
                (MAX_BYTES + 2) // 3
            ):
                raise Retake("Choose a WAV file under 12 MiB.")
            sample = decode(base64.b64decode(payload, validate=True))
            st.session_state.audio_sample = sample
            view.update(
                status="ready",
                name=str(action.get("name", "Voice sample"))[:110],
                rate=sample.rate,
                duration=sample.duration,
                playback=base64.b64encode(sample.playback()).decode("ascii"),
            )
        elif op == "analyze" and st.session_state.get("audio_sample") is not None:
            view.update(
                result=analyze(st.session_state.audio_sample), status="complete"
            )
    except (Retake, binascii.Error, parselmouth.PraatError) as exc:
        view.pop("result", None)
        view.update(
            status="retake",
            error=str(exc)
            if isinstance(exc, Retake)
            else "The sample could not be measured. Try a fresh PCM WAV of a steady vowel.",
        )


workspace(
    key="workspace",
    data={
        "view": st.session_state.get("view", {"status": "waiting", "token": ""}),
        "settings": SETTINGS,
        "study": study_rows(),
    },
    on_action_change=handle_audio,
)
