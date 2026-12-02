"""NeuroVox 2.0 · local acoustic analysis workspace."""

import base64
import binascii
import json
import os
import uuid
from pathlib import Path

import streamlit as st

from accounts.workspace import instrument_gateway, portal
from phase9.ui_shell import footer, header, shell

if "PHASE8_UNLOCK" in os.environ:
    raise RuntimeError("Launch the app with PHASE8_UNLOCK unset.")
st.set_page_config(
    page_title="NeuroVox 2.0",
    layout="wide",
    initial_sidebar_state="auto",
)
UI = Path(__file__).parent / "phase9/ui"
st.html(
    "<style>"
    + (UI / "tokens.css").read_text()
    + (Path(__file__).parent / "accounts/workspace/surfaces.css").read_text()
    + "</style>"
)


def check_lab_access(store):
    if not store.identity:
        raise portal.Denied("Sign in with Google to open Voice Lab.")
    store.input_mode = "Both"
    if store.cfg.get("dsn"):
        # The transaction checks account suspension and session revocation.
        with store.tx() as db:
            portal.apply_lab_settings(store, db)


def handle_audio():
    action = st.session_state["workspace"].action
    if not isinstance(action, dict):
        return
    op, token = action.get("op"), str(action.get("token", ""))[:100]
    if op == "signout":
        portal.signout()
        return
    if op not in ("load", "analyze", "clear"):
        return
    try:
        principal = st.session_state.get("principal")
        store, _, _, _ = portal.context()
        guest = st.session_state.get("guest_demo") if not store.identity else None
        if guest:
            if op == "load" and action.get("task") != "motor":
                return
            if op == "analyze" and not st.session_state.get("view", {}).get("motor"):
                return
            store.input_mode = "Both"
        else:
            if not principal or principal != st.session_state.get("principal"):
                return
            check_lab_access(store)
    except portal.ERRORS:
        st.session_state.pop("view", None)
        st.session_state.pop("audio_sample", None)
        return
    import importlib

    import parselmouth

    import phase9.acoustics as _acoustics_mod
    import phase9.gate as _gate_mod
    import phase9.motor_demo as _motor_mod
    from accounts.workspace.audio import limits, validated
    from neurovoz.inference import classify_sample as classify_maxaccuvocal

    if not hasattr(_acoustics_mod.Retake("check"), "details"):
        _gate_mod = importlib.reload(_gate_mod)
        _acoustics_mod = importlib.reload(_acoustics_mod)
        _motor_mod = importlib.reload(_motor_mod)

    Retake, measure, prepare = _acoustics_mod.Retake, _acoustics_mod.measure, _acoustics_mod.prepare
    predict = _motor_mod.predict
    from phase9.recording_trace import recording_trace
    from screening.duevoci import analyze_passage
    from screening.figshare_inference import classify, classify_bigvsan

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
            limit, max_samples = limits(store.cfg, passage)
            if (
                store.input_mode == "Microphone only"
                and action.get("source") != "microphone"
            ) or (
                store.input_mode == "WAV upload only"
                and action.get("source") == "microphone"
            ):
                raise Retake("This recording method is currently disabled.")
            payload = action.get("wav", "")
            if not isinstance(payload, str) or len(payload) > 4 * ((limit + 2) // 3):
                raise Retake(f"Choose a WAV file under {limit // 2**20} MiB.")
            blob = base64.b64decode(payload, validate=True)
            sample = validated(blob, passage, limit, max_samples)
            view.update(
                task="passage" if passage else "vowel",
                motor=action.get("task") == "motor",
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
            if "motor_result" not in view:
                report = predict(
                    sample,
                    guest or store.identity["sub"],
                    st.session_state.get("motor_history", []),
                    checked_bounds=bounds,
                )
                if view.get("motor") and not report["quality"]["passed"]:
                    raise Retake(" ".join(report["quality"]["issues"]))
            else:
                report = view["motor_result"]
            result = measure(sample, bounds)
            definitions = json.loads(
                (UI.parent / "measure_definitions.json").read_text()
            )
            for row in result["rows"]:
                row["definition"] = definitions[row["name"]]
            result["motor_updrs_report"] = report
            if report.get("quality", {}).get("passed") and "motor_result" not in view:
                view["motor_result"] = report
                st.session_state.motor_history = report["history"]
            if view.get("motor"):
                view.update(result=result, status="complete")
                return
            result["screening"] = classify(result)
            try:
                result["bigvsan"] = classify_bigvsan(sample)
            except (Retake, parselmouth.PraatError):
                result["bigvsan"] = {
                    "status": "insufficient",
                    "reason": "The short-window acoustic measurements could not be extracted.",
                }
            try:
                result["maxaccuvocal"] = classify_maxaccuvocal(sample)
            except (Retake, parselmouth.PraatError, ValueError, OSError):
                result["maxaccuvocal"] = {
                    "status": "insufficient",
                    "reason": "MaxAccuVocal acoustic measurements could not be extracted for this sample.",
                }
            view.update(result=result, status="complete")
    except (Retake, binascii.Error, parselmouth.PraatError) as exc:
        view.pop("result", None)
        view.update(
            status="retake",
            error=str(exc)
            if isinstance(exc, Retake)
            else "The sample could not be measured. Try recording again or upload a fresh PCM WAV.",
            gate_details=getattr(exc, "details", []) if isinstance(exc, Retake) else [],
        )

    except (OSError, ValueError):
        view.pop("result", None)
        view.update(
            status="error",
            error="The server could not complete processing with the installed extractor or model. Contact the operator or retry.",
        )

    finally:
        if view.get("result"):
            view["result"]["csv"] = portal.exported(view).decode()


try:
    store, policy, missing, auth_ready = portal.context()
    page = portal.page_name()
    if page in ("terms", "privacy"):
        title = "Privacy & recordings" if page == "privacy" else "Terms of use"
        body = (
            "Google verifies your identity. Audio and acoustic measurements are processed "
            "on the NeuroVox server during your session. Voice Lab does not add your "
            "recordings or results to a patient history. Downloaded files stay on your device."
            if page == "privacy" else
            "Use your own recordings for research exploration. Model results cannot "
            "diagnose or rule out Parkinson’s disease."
        )
        st.html("<style>" + (UI / "shell.css").read_text() + "</style>" +
                shell(f'<section class="intro"><h1>{title}</h1><p>{body}</p>'
                      '<a href="?page=voice">Return to NeuroVox</a></section>'))
        st.stop()
    if page in ("admin", "admin-login", "inspect"):
        css = (UI / "shell.css").read_text()
        st.html("<style>" + css + "</style>" + '<div class="nv native-chrome">' + header() + "</div>")
        with st.container(key="account_surface"):
            portal.route(store, policy, missing, page, None, auth_ready)
        st.html('<div class="nv native-chrome">' + footer() + "</div>")
        st.stop()
    guest = st.session_state.get("guest_demo") if not store.identity else None
    if not store.identity and not guest:
        instrument_gateway.render(auth_ready)
        st.stop()
    if not guest:
        check_lab_access(store)
except portal.ERRORS as error:
    portal.failure(error)
    st.button("Sign out", on_click=portal.signout)
    st.stop()

# Preserve explicit lab links. New sign-ins land on the dashboard.
page = st.query_params.get("page", "dashboard")
if page not in ("home", "voice", "dashboard", "history", "results"):
    page = "dashboard"

import importlib

import phase9.study as _study_mod
from phase9.acoustics import SETTINGS
from phase9.motor_demo import VERSION as MOTOR_VERSION

if not hasattr(_study_mod, "model_benchmarks"):
    _study_mod = importlib.reload(_study_mod)
model_benchmarks = _study_mod.model_benchmarks
screening_tables = _study_mod.screening_tables
study_rows = _study_mod.study_rows

workspace = st.components.v2.component(
    "neurovox_workspace",
    html=shell((UI / "workspace.html")
    .read_text()
    .replace("<!-- STYLEGUIDE -->", (UI / "styleguide.html").read_text())
    .replace("<!-- PROJECT STORY -->", (UI / "home.html").read_text())
    .replace("<!-- PASSAGE GUIDE -->", (UI / "passage_guide.html").read_text())
    .replace("<!-- MOTOR SCREENS -->", (UI / "motor.html").read_text())
    .replace("<!-- MOTOR CSS -->", (UI / "motor.css").read_text())
    .replace("<!-- MODEL PANEL -->", (UI / "figshare_panel.html").read_text()), workspace=True),
    css=(UI / "tokens.css").read_text() + (UI / "workspace.css").read_text()
    + (UI / "editorial.css").read_text()
    + (UI / "journey.css").read_text()
    + (UI / "shell.css").read_text(),
    js=(UI / "motion.js").read_text() + "\n" + (UI / "player.js").read_text() + "\n" + (UI / "motor.js").read_text() + "\n" + (UI / "journey.js").read_text() + "\n" + (UI / "workspace.js").read_text(),
)


try:
    motor_study = study_rows()
except (OSError, ValueError, KeyError, IndexError):
    motor_study = []

workspace(
    key="workspace",
    data={
        "view": st.session_state.get("view"),
        "access": True,
        "guest": bool(guest),
        "initialPage": page,
        "motorVersion": MOTOR_VERSION,
        "motorHistory": st.session_state.get("motor_history", []),
        "settings": SETTINGS,
        "study": motor_study,
        "screening": screening_tables(),
        "benchmarks": model_benchmarks(),
    },
    on_action_change=handle_audio,
)
