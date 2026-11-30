"""Patient sign-in and live enrollment readiness."""

import logging
from pathlib import Path

import streamlit as st
from psycopg import OperationalError

from . import portal, presentation
from .store import Store

logger = logging.getLogger(__name__)


@st.cache_data(ttl=60, show_spinner=False)
def account_database_ready():
    """Check the deployed runtime role without loading any patient records."""
    try:
        records = st.secrets.get("records", {})
        if not records.get("dsn"):
            logger.warning("NeuroVox database check: records.dsn missing")
            return False
        with Store(records, None, "").tx():
            return True
    except OperationalError as exc:
        message = str(exc).lower()
        reason = next(
            (
                label
                for fragment, label in (
                    ("password authentication failed", "credential rejected"),
                    ("certificate", "TLS certificate verification"),
                    ("timeout", "connection timeout"),
                    ("translate host", "hostname resolution"),
                    ("network is unreachable", "network unreachable"),
                    ("connection refused", "connection refused"),
                )
                if fragment in message
            ),
            "connection failed",
        )
        logger.warning("NeuroVox database check: %s", reason)
    except (FileNotFoundError, *portal.ERRORS) as exc:
        logger.warning("NeuroVox database check: %s", type(exc).__name__)
    return False


def local_preview():
    st.title("Try your microphone", anchor=False)
    st.write("Record a sustained “ah” or choose a WAV to see its waveform and hear it back. "
             "Audio stays in this browser tab. Closing the page clears the preview.")
    preview = st.components.v2.component(
        "nv_local_preview",
        html="""<section class="local-preview" aria-label="Voice preview">
          <button class="mic">Record my voice</button><button class="stop" hidden>Stop recording</button>
          <label>Choose a WAV <input type="file" accept=".wav,audio/wav"></label>
          <output aria-live="polite"></output>
          <canvas hidden width="960" height="170" aria-label="Full audio waveform"></canvas>
          <audio hidden controls aria-label="Recording playback"></audio>
          <button class="clear" hidden>Clear preview</button></section>""",
        css="""button,label{display:inline-block;margin:4px;padding:.65rem;font:inherit}
          button{min-height:44px;cursor:pointer}input{max-width:100%}
          output,canvas,audio{display:block;width:100%;margin:.6rem 0}
          canvas{border-radius:8px} [hidden]{display:none}""",
        js=Path(__file__).with_name("local_preview.js").read_text(),
    )
    preview(key="local_voice_preview")


def signin_panel(store, auth_ready, setup_pending):
    waiting = "Patient enrollment is temporarily unavailable."
    if setup_pending and account_database_ready():
        waiting = "Patient enrollment will open after the consent policy is approved."
    left, right = st.columns([1.07, 1], vertical_alignment="center")
    with left:
        presentation.hero()
    with right, st.container(key="signin_card"):
        if store.identity:
            local_preview()
            st.caption(waiting + " Saved tests and screening require enrollment.")
            st.button("Sign out", on_click=portal.signout)
        else:
            st.title("Sign in to NeuroVox", anchor=False)
            st.write("Use your Google account to open your private workspace.")
            if st.button(
                "Continue with Google",
                key="google_login",
                width="stretch",
                disabled=not auth_ready,
            ):
                with st.spinner("Opening Google…"):
                    st.login()
            if not auth_ready:
                st.info("Google sign-in is temporarily unavailable.")
            elif setup_pending:
                st.caption("After signing in, review the terms to see the workspace available to you.")
        st.write(
            "Google handles your password. You decide whether to share your medical history and voice recordings."
        )
        st.markdown(
            "[Privacy & recordings](?page=privacy) · [Terms of use](?page=terms)"
        )
        st.write(
            "Research screening support. A voice test cannot diagnose Parkinson’s."
        )
        if revision := portal.checkout_revision():
            st.write("Release · " + revision)
