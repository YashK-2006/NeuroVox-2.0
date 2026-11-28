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
from phase9.story import story_facts
from phase9.study import study_rows
from phase9.vowel import TIP
from screening.figshare_inference import classify, classify_bigvsan

RESEARCH_MODE = os.environ.get("NEUROVOX_FIGSHARE_RESEARCH") == "1"

if "PHASE8_UNLOCK" in os.environ:
    raise RuntimeError("Launch the app with PHASE8_UNLOCK unset.")
st.set_page_config(
    page_title="NeuroVox 2.0",
    layout="wide",
    initial_sidebar_state="collapsed",
)
UI = Path(__file__).parent / "phase9/ui"
st.html("""<style>
[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
[data-testid="stAppViewContainer"],.stApp{background:radial-gradient(ellipse at 18% -5%,#292446 0,transparent 48%),radial-gradient(ellipse at 92% 16%,#162c46 0,transparent 45%),#090e1b;color-scheme:dark;}
[data-testid="stMainBlockContainer"]{width:100%;max-width:1330px;padding:0 clamp(16px,4.2vw,60px) 30px;box-sizing:border-box}
</style>""")
story = (UI / "story/story.html").read_text()
for mode in ("frequency", "amplitude"):
    encoded = base64.b64encode((UI / f"story/{mode}.png").read_bytes()).decode("ascii")
    story = story.replace(
        f"STORY_{mode.upper()}_PNG", "data:image/png;base64," + encoded
    )
workspace = st.components.v2.component(
    "neurovox_workspace",
    html=(UI / "workspace.html").read_text().replace("<!-- PROJECT STORY -->", story).replace(
        "<!-- FIGSHARE RESEARCH -->", (UI / "figshare_panel.html").read_text() if RESEARCH_MODE
        else '<h2>Acoustic measurements only</h2><p class="guide">This workspace reports voice measurements. Disease classification is disabled.</p>'
    ),
    css=(UI / "workspace.css").read_text() + (UI / "story/story.css").read_text(),
    js=(UI / "workspace.js").read_text(),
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
            payload = action.get("wav", "")
            if not isinstance(payload, str) or len(payload) > 4 * (
                (MAX_BYTES + 2) // 3
            ):
                raise Retake("Choose a WAV file under 12 MiB.")
            sample = decode(base64.b64decode(payload, validate=True))
            view.update(
                name=str(action.get("name", "Voice sample"))[:110],
                rate=sample.rate,
                duration=sample.duration,
                playback=base64.b64encode(sample.playback()).decode("ascii"),
            )
            try:
                bounds = prepare(sample)
            except Retake as exc:
                if str(exc).endswith(TIP):
                    view["trace"] = recording_trace(sample, None)
                raise
            view["trace"] = recording_trace(sample, bounds)
            st.session_state.audio_sample = (sample, bounds)
            if RESEARCH_MODE:
                result = measure(sample, bounds)
                result["screening"] = classify(result)
                result["bigvsan"] = classify_bigvsan(sample)
                view["result"] = result
            view["status"] = "complete" if RESEARCH_MODE else "ready"
        elif op == "analyze" and not RESEARCH_MODE and st.session_state.get("audio_sample") is not None:
            view.update(result=measure(*st.session_state.audio_sample), status="complete")
    except (Retake, binascii.Error, parselmouth.PraatError) as exc:
        view.pop("result", None)
        view.update(
            status="retake",
            error=str(exc)
            if isinstance(exc, Retake)
            else "The sample could not be measured. Try a fresh PCM WAV of one steady “ah” (/a/).",
        )


workspace(
    key="workspace",
    data={
        "view": st.session_state.get("view", {"status": "waiting", "token": ""}),
        "settings": SETTINGS,
        "study": study_rows(),
        "story": story_facts(),
    },
    on_action_change=handle_audio,
)
