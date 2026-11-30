"""Shared account surfaces, typography and decorative voice ribbon."""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent


def style():
    css = (HERE / "surfaces.css").read_text()
    st.html("<style>" + css + "</style>")
    widget = st.components.v2.component(
        "nv_preferences",
        html='<div class="nv-pref"><label>Appearance <select aria-label="Appearance"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select></label></div>',
        css=".nv-pref{font:500 .83rem system-ui;text-align:right;color:var(--nv-ink);padding:.5rem 0}.nv-pref select{font:inherit;background:var(--nv-panel);color:var(--nv-ink);border:1px solid var(--nv-line);border-radius:8px;padding:.55rem;min-height:44px}",
        js="""
    export default function(c){const el=c.parentElement.querySelector("select"),html=document.documentElement;
      const mq=matchMedia("(prefers-color-scheme:dark)");
      let theme="system";try{theme=localStorage.getItem("nv-appearance")||"system"}catch(e){}
      el.value=theme;
      function apply(){html.dataset.nvTheme=el.value==="system"?(mq.matches?"dark":"light"):el.value}
      el.onchange=()=>{apply();try{localStorage.setItem("nv-appearance",el.value)}catch(e){}};
      apply();mq.addEventListener("change",apply);return ()=>mq.removeEventListener("change",apply);
    }""",
    )
    widget(key="nv_appearance")


def hero():
    st.html(
        '<div class="nv-hero"><div class="nv-brand">◖ NeuroVox</div><h1>Your voice,<br/>in focus.</h1><p>Explore what a sustained vowel can reveal about pitch, timing and voice quality.</p><img class="nv-ribbon" src="app/static/neurovox/voice-ribbon.svg" alt=""/><ol><li>Sign in</li><li>Complete profile</li><li>Record voice</li></ol></div>'
    )


def step(label, position):
    steps = [
        "Welcome",
        "Consent",
        "Personal details",
        "Medical history",
        "Questionnaire",
        "Done",
    ]
    st.caption(f"Step {position} of 6 · {label}")
    st.progress(position / len(steps))
