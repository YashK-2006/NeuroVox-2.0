"""Patient-entered history and versioned, descriptive symptom questionnaires."""

from uuid import uuid4

import streamlit as st
from psycopg.types.json import Jsonb

from .presentation import step
from .store import Denied

VERSION = "symptoms-1"
DECLINE = "Prefer not to answer"
QUESTIONS = {
    "tremor": "Hand or limb shaking",
    "slowness": "Slower movement",
    "stiffness": "Muscle stiffness",
    "walking": "Difficulty walking",
    "balance": "Difficulty balancing",
    "volume": "A quieter voice",
    "clarity": "Less clear speech",
    "handwriting": "Changes in handwriting",
    "sleep": "Disturbed sleep",
    "smell": "Reduced sense of smell",
}
MEDICAL = {
    "diagnosis": "Existing Parkinson’s diagnosis",
    "duration": "Duration of symptoms",
    "neurology": "Neurological conditions",
    "medication": "Current medications",
    "family": "Family history of Parkinson’s",
    "tremor": "History of tremors",
    "movement": "Movement difficulties",
    "speech": "Speech or voice changes",
    "balance": "Balance or coordination difficulties",
    "history": "Other relevant medical history",
}


def profile(store, account):
    with store.tx() as db:
        row = (
            db.execute("SELECT * FROM nv.patient WHERE account_id=nv.me()").fetchone()
            or {}
        )
        draft = db.execute(
            "SELECT * FROM nv.personal_draft WHERE owner=nv.me()"
        ).fetchone()
        prefs = db.execute(
            "SELECT value FROM nv.setting WHERE name='languages'"
        ).fetchone()
    st.caption(f"Patient ID · {account['id']}")
    if account["email"]:
        st.text(account["email"])
    if not draft:
        step("Personal details", 3)
        st.title("Your personal details", anchor=False)
        with st.form("personal_details"):
            name = st.text_input(
                "Full name",
                row.get("full_name", account["display_name"]),
                max_chars=120,
            )
            age = st.number_input(
                "Age in years (optional)",
                min_value=18,
                max_value=120,
                value=row.get("age"),
                step=1,
            )
            gender = st.text_input("Gender", row.get("gender", DECLINE), max_chars=80)
            language = st.text_input(
                "Preferred language", row.get("language", DECLINE), max_chars=80
            )
            if prefs:
                st.caption("Supported contact languages · " + prefs["value"])
            submit = st.form_submit_button("Save and continue")
        if submit:
            if not name.strip():
                raise Denied("Enter your full name.")
            with store.tx() as db:
                store._current(db)
                db.execute(
                    """INSERT INTO nv.personal_draft VALUES(nv.me(),%s,%s,%s,%s) ON CONFLICT(owner) DO UPDATE SET
                full_name=excluded.full_name,age=excluded.age,gender=excluded.gender,language=excluded.language""",
                    (name.strip(), age, gender, language),
                )
            st.rerun()
        return
    name, age, gender, language = (
        draft[k] for k in ("full_name", "age", "gender", "language")
    )
    step("Medical history", 4)
    st.title("Your medical history", anchor=False)
    st.write(
        "These answers are optional. The authorized reviewer can read the details you share."
    )
    with st.form("medical_profile"):
        values = {
            k: st.text_input(
                label + " (optional)",
                (row.get("medical") or {}).get(k, ""),
                max_chars=500,
            )
            for k, label in MEDICAL.items()
        }
        checked = st.checkbox(
            "I consent to storing the details I provide and to review by authorized NeuroVox administrators. Blank medical fields mean I prefer not to answer."
        )
        submit = st.form_submit_button("Save profile and continue")
    if submit:
        if not checked or not name.strip():
            raise Denied("Enter your name and confirm consent before saving.")
        with store.tx() as db:
            store._current(db)
            db.execute(
                """INSERT INTO nv.patient(account_id,full_name,age,gender,language,medical,policy)
             VALUES(nv.me(),%s,%s,%s,%s,%s,%s) ON CONFLICT(account_id) DO UPDATE SET
             full_name=excluded.full_name,age=excluded.age,gender=excluded.gender,language=excluded.language,
             medical=excluded.medical,policy=excluded.policy,updated=now()""",
                (
                    name.strip(),
                    age,
                    gender.strip() or DECLINE,
                    language.strip() or DECLINE,
                    Jsonb(values),
                    store.digest,
                ),
            )
            db.execute("DELETE FROM nv.personal_draft WHERE owner=nv.me()")
        st.query_params["page"] = "questionnaire"
        st.rerun()


def questionnaire(store):
    step("Screening questionnaire", 5)
    st.title("Your symptom questionnaire", anchor=False)
    st.write(
        "During the past four weeks, how much have you noticed each change? These answers describe your experience and do not diagnose Parkinson’s."
    )
    with store.tx() as db:
        cfg = db.execute(
            "SELECT value FROM nv.setting WHERE name='questionnaire'"
        ).fetchone()
    version = cfg["value"] if cfg else VERSION
    options = ["None", "Mild", "Moderate", "Severe", DECLINE]
    op = st.session_state.setdefault("questionnaire_operation", uuid4())
    with st.form("questions"):
        values = {
            k: st.selectbox(v, options, index=None, key="question_" + k)
            for k, v in QUESTIONS.items()
        }
        values["duration"] = st.selectbox(
            "How long have you noticed these symptoms?",
            [
                "No symptoms",
                "Less than a month",
                "1–6 months",
                "More than 6 months",
                DECLINE,
            ],
            index=None,
        )
        values["frequency"] = st.selectbox(
            "How often do they occur?",
            ["Never", "Occasionally", "Most days", "Every day", DECLINE],
            index=None,
        )
        if version == "symptoms-2":
            values["daily_impact"] = st.selectbox(
                "How much do symptoms affect daily activities?", options, index=None
            )
        submit = st.form_submit_button("Save questionnaire")
    if submit:
        if not all(values.values()):
            raise Denied(
                "Choose a response for each question. You can select “Prefer not to answer”."
            )
        with store.tx() as db:
            store._current(db)
            db.execute(
                """INSERT INTO nv.questionnaire(owner,version,answers,policy,operation)
              VALUES(nv.me(),%s,%s,%s,%s) ON CONFLICT(owner,operation) DO NOTHING""",
                (version, Jsonb(values), store.digest, op),
            )
        st.session_state.pop("questionnaire_operation", None)
        st.query_params["page"] = "dashboard"
        st.rerun()


def request_form(store):
    with st.expander("Access, correct or delete my data"):
        with st.form("privacy_request"):
            kind = st.selectbox("Request type", ["Access", "Correction", "Deletion"])
            info = st.text_area("Describe your request", max_chars=1000)
            submit = st.form_submit_button("Submit request")
        with store.tx() as db:
            if submit:
                if not info.strip():
                    raise Denied("Describe the record or change you are requesting.")
                db.execute(
                    "INSERT INTO nv.request(owner,kind,description) VALUES(nv.me(),%s,%s)",
                    (kind, info.strip()),
                )
                st.success("Your request was recorded.")
            rows = db.execute(
                "SELECT kind,state,created FROM nv.request WHERE owner=nv.me() ORDER BY created DESC LIMIT 20"
            ).fetchall()
        if rows:
            st.table(rows)
