"""Restricted, database-backed staff workspace. All queries run as nv_runtime with RLS."""

import base64
import csv
from datetime import date, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from uuid import UUID

import pandas as pd
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from . import phone, portal
from .store import Denied

SECTIONS = {
    "Dashboard": "reports",
    "Patient Management": "patients",
    "Medical Records": "patients",
    "Screening Questionnaires": "patients",
    "Test Results": "recordings",
    "Voice Recordings": "recordings",
    "Analytics and Reports": "reports",
    "Notifications": "patients",
    "Administrator Management": "super",
    "Audit Logs": "audit",
    "System Health": "console",
    "Application Settings": "super",
    "Privacy and Consent": "patients",
}


def require(db, cap, fresh=False):
    if not db.execute("SELECT nv.can(%s,%s) AS ok", (cap, fresh)).fetchone()["ok"]:
        raise Denied(
            "This action requires the assigned permission and current administrator verification."
        )


def log(db, name, target=None):
    db.execute("SELECT nv.event(%s,%s,'authorized')", (name, target))


def grid(rows, empty="No matching records."):
    if rows:
        st.table(pd.DataFrame(rows))
    else:
        st.info(empty)


def page_controls(tag):
    return 25 * (
        st.number_input("Page", min_value=1, value=1, step=1, key="pg_" + tag) - 1
    )


def dates():
    a, b = st.columns(2)
    start = a.date_input("From (UTC)", date.today() - timedelta(days=29))
    end = b.date_input("Through (UTC)", date.today())
    if start > end:
        raise Denied("Choose an end date on or after the start.")
    return start, end


def export(store, label, rows, cap, patient=None):
    if not rows:
        return
    kind = st.radio("File format", ["CSV", "PDF"], horizontal=True, key="kind_" + label)
    purpose = (
        st.text_input("Operational purpose", max_chars=120, key="purpose_" + label)
        if patient
        else None
    )
    if st.button("Prepare " + label, key="export_" + label):
        if patient and not (purpose or "").strip():
            raise Denied("Specify the purpose for this individual report.")
        with store.tx() as db:
            require(db, cap)
            if patient:
                require(db, "export", True)
                # Keep free text and medical detail out of the audit log.
                db.execute(
                    "INSERT INTO nv.export_purpose(actor,patient,purpose) VALUES(nv.me(),%s,%s)",
                    (patient, purpose.strip()),
                )
            log(db, "export_" + label.lower().replace(" ", "_"), patient)
        headers = list(rows[0])
        if kind == "CSV":
            out = StringIO()
            w = csv.writer(out)
            w.writerow(headers)
            for row in rows:
                w.writerow(
                    [
                        (
                            "'" + v
                            if isinstance(v, str)
                            and v.lstrip().startswith(("=", "+", "-", "@"))
                            else v
                        )
                        for v in row.values()
                    ]
                )
            data = out.getvalue().encode("utf-8-sig")
        else:
            import textwrap

            out = BytesIO()
            lines = []
            for r in rows:
                for k, v in r.items():
                    lines.extend(textwrap.wrap(f"{k}: {v}", 82) or [""])
                lines.append("")
            with PdfPages(out) as pdf:
                for at in range(0, len(lines), 46):
                    fig = Figure(figsize=(8.27, 11.69))
                    fig.text(0.07, 0.95, label, fontsize=16)
                    fig.text(
                        0.07,
                        0.91,
                        "\n".join(lines[at : at + 46]),
                        va="top",
                        fontsize=9,
                        parse_math=False,
                    )
                    pdf.savefig(fig)
            data = out.getvalue()
        portal.private_component(
            "report", {"file": base64.b64encode(data).decode(), "format": kind}
        )


def overview(store):
    start, end = dates()
    unit = st.radio("Chart interval", ["day", "week", "month"], horizontal=True)
    with store.tx() as db:
        require(db, "reports")
        metrics = db.execute(
            "SELECT nv.overview(%s,%s) AS metrics", (start, end)
        ).fetchone()["metrics"]
        activity = db.execute(
            "SELECT * FROM nv.activity(%s,%s,%s)", (start, end, unit)
        ).fetchall()
        distribution = db.execute(
            "SELECT * FROM nv.distribution(%s,%s)", (start, end)
        ).fetchall()
        recent = db.execute("SELECT * FROM nv.recent_activity()").fetchall()
        log(db, "aggregate_report")
    cols = st.columns(3)
    for i, (key, val) in enumerate(metrics.items()):
        cols[i % 3].metric(key, f"{val:,}")
    n = metrics["Tests started in range"]
    st.write(
        "Completed analyses / started tests · "
        + (
            f"{metrics['Completed analyses in range']}/{n}"
            if n
            else "No tests in range"
        )
    )
    if activity:
        export(store, "Registrations and usage", activity, "reports")
        st.bar_chart(pd.DataFrame(activity).set_index("period"))
    st.subheader("Recent activity")
    grid(recent, "No activity yet.")
    st.subheader("Research classifications by model")
    grid(distribution, "No saved screening outputs in this period.")
    export(store, "Screening distribution", distribution, "reports")
    export(
        store,
        "Aggregate activity",
        [{"measure": k, "value": v} for k, v in metrics.items()],
        "reports",
    )


def patients(store, section):
    search = st.text_input(
        "Find by patient ID, name, email or verified phone", max_chars=120
    )
    with st.expander("Patient filters"):
        a, b = st.columns(2)
        start = a.date_input("Registered from", None)
        end = b.date_input("Registered through", None)
        age = a.number_input("Minimum age", min_value=0, max_value=120, value=None)
        gender = b.text_input("Gender (exact)")
        status = a.selectbox("Account status", ["Any", "Active", "Suspended"])
        screened = b.selectbox("Questionnaire", ["Any", "Complete", "Incomplete"])
    offset = page_controls("patients")
    parts = ["true"]
    args = []
    if search:
        parts.append(
            "(p.full_name ILIKE %s OR a.display_name ILIKE %s OR a.email ILIKE %s OR a.id::text ILIKE %s OR nv.patient_phone(a.id) ILIKE %s)"
        )
        args.extend(["%" + search + "%"] * 5)
    for value, cond in (
        (start, "a.created::date >= %s"),
        (end, "a.created::date <= %s"),
        (age, "p.age >= %s"),
        (gender, "lower(p.gender)=lower(%s)"),
    ):
        if value is not None and value != "":
            parts.append(cond)
            args.append(value)
    if status != "Any":
        parts.append("a.active=%s")
        args.append(status == "Active")
    if screened != "Any":
        parts.append("EXISTS(SELECT FROM nv.questionnaire q WHERE q.owner=a.id)=%s")
        args.append(screened == "Complete")
    with store.tx() as db:
        require(db, "patients")
        rows = db.execute(
            """SELECT a.id,coalesce(p.full_name,a.display_name) AS name,p.age,p.gender,a.created AS registered,
          CASE WHEN a.issuer='urn:neurovox:mobile' THEN 'Mobile' ELSE 'Google' END AS registration_method,
          p.account_id IS NOT NULL AS profile_complete,a.active,a.last_active,
          CASE WHEN nv.can('recordings') THEN (SELECT count(*) FROM nv.test_session t WHERE t.owner=a.id) END AS tests,
          CASE WHEN nv.can('recordings') THEN (SELECT count(*) FROM nv.recording r WHERE r.owner=a.id AND r.state='ready') END AS saved_recordings,
          (SELECT jsonb_strip_nulls(jsonb_build_object('Figshare',z.snapshot->'result'->'screening'->>'label','BigVSAN',z.snapshot->'result'->'bigvsan'->>'label','DueVoci',z.snapshot->'result'->'duevoci'->>'label'))
           FROM nv.recording r JOIN nv.analysis z ON z.recording=r.id WHERE r.owner=a.id AND r.state='ready' ORDER BY r.saved DESC LIMIT 1) AS latest_research_labels FROM nv.account a LEFT JOIN nv.patient p ON p.account_id=a.id
          WHERE """
            + " AND ".join(parts)
            + " ORDER BY a.created DESC,a.id LIMIT 25 OFFSET %s",
            (*args, offset),
        ).fetchall()
        log(db, "patient_directory")
    grid(rows)
    if not rows:
        return
    names = {r["id"]: r["name"] for r in rows}
    target = st.selectbox(
        "Open a patient record",
        list(names),
        format_func=lambda v: f"{names[v]} · {v}",
        index=None,
    )
    if not target:
        return
    with store.tx() as db:
        require(db, "patients")
        log(db, "patient_record_access", target)
        log(db, "medical_history_access", target)
        events = (
            db.execute(
                "SELECT action,outcome,occurred FROM nv.security_event WHERE resource=%s ORDER BY occurred DESC LIMIT 25",
                (target,),
            ).fetchall()
            if db.execute("SELECT nv.can('audit') AS ok").fetchone()["ok"]
            else []
        )
        profile = db.execute(
            """SELECT a.id,a.email,nv.patient_phone(a.id) AS mobile,a.created,a.last_active,p.full_name,p.age,p.gender,p.language,p.medical
              FROM nv.account a LEFT JOIN nv.patient p ON p.account_id=a.id WHERE a.id=%s""",
            (target,),
        ).fetchone()
        questions = db.execute(
            "SELECT version,completed,answers FROM nv.questionnaire WHERE owner=%s ORDER BY completed DESC LIMIT 100",
            (target,),
        ).fetchall()
        notes = db.execute(
            "SELECT note,follow_up,created,author FROM nv.review WHERE patient=%s ORDER BY created DESC LIMIT 30",
            (target,),
        ).fetchall()
        consents = db.execute(
            "SELECT p.version,c.accepted FROM nv.acceptance c JOIN nv.policy p ON c.policy=p.digest WHERE c.account_id=%s ORDER BY c.accepted DESC",
            (target,),
        ).fetchall()
        tests = (
            db.execute(
                """SELECT r.id,r.title,r.saved,r.quality,r.duration,s.snapshot->>'spec' AS version,s.snapshot->>'task' AS task,
              s.snapshot->'result'->'rows' AS measures,s.snapshot->'result'->'screening'->>'label' AS figshare,
              s.snapshot->'result'->'bigvsan'->>'label' AS bigvsan,s.snapshot->'result'->'duevoci'->>'label' AS duevoci,s.snapshot->'settings' AS config
              FROM nv.recording r JOIN nv.analysis s ON s.recording=r.id WHERE r.owner=%s AND r.state='ready' ORDER BY r.saved DESC LIMIT 100""",
                (target,),
            ).fetchall()
            if db.execute("SELECT nv.can('recordings') AS ok").fetchone()["ok"]
            else []
        )
    st.subheader("Patient profile")
    st.json(
        {
            k: str(v) if v is not None else None
            for k, v in profile.items()
            if k != "medical"
        }
    )
    st.write("Policy acceptances")
    grid(consents)
    if profile["medical"]:
        st.subheader("Reported medical history")
        st.table(
            [
                {"Field": k, "Response": v or "Withheld"}
                for k, v in profile["medical"].items()
            ]
        )
    st.subheader("Questionnaire history")
    grid(
        [
            {"version": r["version"], "date": r["completed"], **r["answers"]}
            for r in questions
        ]
    )
    if len(questions) > 1:
        symptom = st.selectbox(
            "Reported symptom trend",
            [
                "tremor",
                "slowness",
                "stiffness",
                "walking",
                "balance",
                "volume",
                "clarity",
                "handwriting",
                "sleep",
                "smell",
            ],
        )
        levels = {"None": 0, "Mild": 1, "Moderate": 2, "Severe": 3}
        trend = [
            {"date": q["completed"], "Reported severity": levels[q["answers"][symptom]]}
            for q in questions
            if q["answers"].get(symptom) in levels
        ]
        if len(trend) > 1:
            st.line_chart(pd.DataFrame(trend).set_index("date"))
            st.caption("Self-reported severity ranges from 0 (none) to 3 (severe).")
    st.subheader("Saved test history")
    summary = [
        {k: v for k, v in r.items() if k not in ("measures", "config")} for r in tests
    ]
    grid(summary)
    choices = sorted(
        {
            m["name"]
            for r in tests
            for m in r["measures"] or []
            if m.get("value") is not None
        }
    )
    if choices:
        measure = st.selectbox("Measurement trend", choices)
        import json

        trends = [
            {
                "date": r["saved"],
                "value": m["value"],
                "unit": m.get("unit"),
                "config": json.dumps(r["config"], sort_keys=True),
            }
            for r in tests
            for m in r["measures"] or []
            if m["name"] == measure and m.get("value") is not None
        ]
        if len({(r["unit"], r["config"]) for r in trends}) == 1 and len(trends) > 1:
            st.line_chart(pd.DataFrame(trends).set_index("date")["value"])
        else:
            grid([{k: v for k, v in r.items() if k != "config"} for r in trends])
    export(store, "Individual test history", summary, "recordings", target)
    export(
        store,
        "Individual screening report",
        [
            {
                "patient_id": target,
                "version": r["version"],
                "completed": r["completed"],
                **r["answers"],
            }
            for r in questions
        ],
        "patients",
        target,
    )
    if events:
        st.subheader("Administrative history")
        grid(events)
    st.subheader("Review notes")
    grid(notes, "No review notes.")
    with st.form("note_" + str(target)):
        note = st.text_area("Attributed review note", max_chars=2000)
        flag = st.checkbox("Reviewer requests follow-up")
        if st.form_submit_button("Add note"):
            if not note.strip():
                raise Denied("Enter a review note.")
            with store.tx() as db:
                require(db, "patients")
                db.execute(
                    "INSERT INTO nv.review(patient,author,note,follow_up) VALUES(%s,nv.me(),%s,%s)",
                    (target, note.strip(), flag),
                )
            st.rerun()


def management(store):
    with store.tx() as db:
        require(db, "super")
        rows = db.execute("SELECT * FROM nv.role_list()").fetchall()
    grid(rows)
    with st.form("access_change"):
        target = st.text_input("Verified account ID")
        action = st.selectbox(
            "Action",
            [
                "Invite administrator",
                "administrator",
                "super",
                "revoke",
                "sessions",
                "Suspend account",
                "Reactivate account",
            ],
        )
        dest = st.text_input(
            "Approved second-factor phone for assignment (international format)"
        )
        caps = st.multiselect(
            "Permissions",
            ["patients", "recordings", "reports", "audit", "export", "delete"],
        )
        check = st.checkbox("I confirm this account and access change.")
        submit = st.form_submit_button("Apply change")
    if submit:
        if not check:
            raise Denied("Confirm the change first.")
        try:
            target = UUID(target)
        except ValueError:
            raise Denied("Enter a valid patient ID.") from None
        with store.tx() as db:
            require(db, "super", True)
            if action == "Invite administrator":
                db.execute("SELECT nv.invite(%s,%s,%s)", (target, dest, caps))
                st.success(
                    "Invitation created for the verified account. It is available on the staff sign-in page for 48 hours."
                )
                return
            db.execute(
                "SELECT nv.admin_change(%s,%s,%s,%s,%s)",
                (
                    target,
                    "active" if action.endswith("account") else action,
                    action == "Reactivate account",
                    dest or None,
                    caps,
                ),
            )
        st.rerun()


def dashboard(store):
    with store.tx() as db:
        require(db, "console")
        caps = {
            r["cap"]
            for r in db.execute(
                "SELECT cap FROM unnest(%s::text[]) cap WHERE nv.can(cap)",
                (list(set(SECTIONS.values())),),
            )
        }
    choices = [s for s, cap in SECTIONS.items() if cap in caps]
    with st.sidebar:
        st.title("NeuroVox staff", anchor=False)
        section = st.radio("Workspace", choices)
        portal.link("Verify again", "admin-login")
        st.button("Logout", on_click=portal.signout)
    st.title(section, anchor=False)
    if section in ("Dashboard", "Analytics and Reports"):
        overview(store)
    elif section in (
        "Patient Management",
        "Medical Records",
        "Screening Questionnaires",
    ):
        patients(store, section)
    elif section == "Voice Recordings":
        portal.library(store, True)
    elif section == "Administrator Management":
        management(store)
    elif section == "Test Results":
        offset = page_controls("tests")
        with store.tx() as db:
            require(db, "recordings")
            rows = db.execute(
                """SELECT t.id,t.owner,t.task,t.started,r.quality,r.state,s.snapshot->>'spec' AS model_version,r.id AS recording,
            (SELECT CASE WHEN approved THEN 'Reviewed' ELSE 'Needs follow-up' END FROM nv.record_review v WHERE v.recording=r.id) AS review_status
            FROM nv.test_session t LEFT JOIN nv.recording r ON r.id=t.recording LEFT JOIN nv.analysis s ON s.recording=r.id ORDER BY t.started DESC,t.id LIMIT 25 OFFSET %s""",
                (offset,),
            ).fetchall()
            log(db, "test_directory")
        grid(rows)
        for r in rows:
            if r["state"] == "ready":
                portal.link(
                    "Review " + str(r["id"]),
                    "inspect",
                    r["recording"],
                    key="test_" + str(r["id"]),
                )
    elif section in ("Notifications", "Privacy and Consent"):
        offset = page_controls("requests")
        with store.tx() as db:
            require(db, "patients")
            requests = db.execute(
                "SELECT id,owner,kind,description,state,created FROM nv.request ORDER BY created DESC,id LIMIT 25 OFFSET %s",
                (offset,),
            ).fetchall()
            log(db, "privacy_request_directory")
        grid(requests, "No patient requests.")
        if requests:
            rid = st.selectbox("Request", [r["id"] for r in requests])
            state = st.selectbox("Disposition", ["In review", "Resolved"])
            if st.button("Update disposition"):
                with store.tx() as db:
                    require(db, "patients", True)
                    db.execute(
                        "UPDATE nv.request SET state=%s WHERE id=%s", (state, rid)
                    )
                st.rerun()
    elif section == "Audit Logs":
        offset = page_controls("audit")
        with store.tx() as db:
            require(db, "audit")
            rows = db.execute(
                """SELECT actor,action,resource,outcome,occurred FROM nv.security_event UNION ALL
            SELECT actor,kind,recording,outcome,occurred FROM nv.access_event ORDER BY occurred DESC LIMIT 25 OFFSET %s""",
                (offset,),
            ).fetchall()
        grid(rows)
        export(store, "Administrative activity", rows, "audit")
    elif section == "System Health":
        import httpx

        from .portal import GOOGLE

        with store.tx() as db:
            require(db, "console")
            db.execute("SELECT 1")
        st.write("PostgreSQL · connected")
        st.write("Streamlit runtime · " + st.__version__)
        st.write(
            "SMS verification · "
            + ("configured" if phone.ready(store.sms, "mobile") else "unconfigured")
        )
        for path in (
            "screening/figshare_model.json",
            "screening/bigvsan_model.json",
            "reports/duevoci_three_cohort/DueVoci-v2.json",
        ):
            st.write(
                Path(path).name
                + " · "
                + ("installed" if Path(path).is_file() else "missing")
            )
        if st.button("Check provider connectivity"):
            try:
                st.write(
                    "Google discovery · "
                    + (
                        "reachable"
                        if httpx.get(
                            GOOGLE + "/.well-known/openid-configuration", timeout=5
                        ).is_success
                        else "unavailable"
                    )
                )
            except httpx.HTTPError:
                st.write("Google discovery · unavailable")
            store.s3()
            st.success("S3 principal and bucket safeguards verified.")
    else:
        with store.tx() as db:
            require(db, "super")
            values = {
                r["name"]: r["value"] for r in db.execute("SELECT * FROM nv.setting")
            }
            options = db.execute(
                "SELECT retention_options FROM nv.policy WHERE current"
            ).fetchone()["retention_options"]
        with st.form("settings"):
            languages = st.text_input(
                "Supported contact languages",
                values.get("languages", "English"),
                max_chars=300,
            )
            forms = ["symptoms-1", "symptoms-2"]
            questionnaire = st.selectbox(
                "Questionnaire version",
                forms,
                index=forms.index(values.get("questionnaire", forms[0])),
            )
            modes = ["Both", "Microphone only", "WAV upload only"]
            input_mode = st.selectbox(
                "Enabled recording methods",
                modes,
                index=modes.index(values.get("input_mode", "Both")),
            )
            retention = (
                st.selectbox(
                    "Approved retention for new recordings (days)",
                    options,
                    index=options.index(int(values["retention_days"]))
                    if options and values.get("retention_days")
                    else 0,
                )
                if options
                else None
            )
            message = st.text_input(
                "Announcement", values.get("announcement", ""), max_chars=500
            )
            limit = st.number_input(
                "Maximum audio size (MiB)", 1, 40, int(values.get("limit_mib", 40))
            )
            maintenance = st.checkbox(
                "Pause Voice Lab", value=values.get("maintenance") == "on"
            )
            save = st.form_submit_button("Save settings")
        if save:
            with store.tx() as db:
                require(db, "super", True)
                for k, v in (
                    ("languages", languages),
                    ("questionnaire", questionnaire),
                    ("input_mode", input_mode),
                    ("announcement", message),
                    ("limit_mib", str(limit)),
                    ("maintenance", "on" if maintenance else "off"),
                ):
                    db.execute("SELECT nv.change_setting(%s,%s)", (k, v))
                if retention:
                    db.execute(
                        "SELECT nv.change_setting('retention_days',%s)",
                        (str(retention),),
                    )
            st.rerun()
