"""Run only against a freshly migrated isolated Unix-socket PostgreSQL test cluster."""

import os
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row


def run():
    host = os.environ["NV_TEST_SOCKET"]
    if not Path(host).resolve().as_posix().startswith("/private/tmp/nv-management."):
        raise RuntimeError("A private disposable management-test cluster is required.")
    with psycopg.connect(
        host=host, port=55494, dbname="postgres", row_factory=dict_row
    ) as db:
        try:
            suite(db)
        finally:
            db.rollback()


def suite(db):
    google = "https://accounts.google.com"
    key = lambda: sha256(os.urandom(32)).hexdigest()
    operator = key()
    a, b, admin = [uuid4() for _ in range(3)]
    policy = key()

    def user(actor, proof=""):
        db.execute("SET LOCAL ROLE nv_runtime")
        db.execute(
            "SELECT set_config('nv.issuer',%s,true),set_config('nv.subject',%s,true),set_config('nv.mfa',%s,true)",
            (google, str(actor), proof),
        )

    def scalar(q, args=()):
        return next(iter(db.execute(q, args).fetchone().values()))

    db.execute(
        "INSERT INTO nv.policy VALUES(%s,%s,CURRENT_DATE,'Controlled test','Controlled test',true)",
        (policy, policy),
    )
    for pid in (a, b, admin):
        db.execute(
            "INSERT INTO nv.account(id,issuer,subject,display_name) VALUES(%s,%s,%s,'Controlled test')",
            (pid, google, str(pid)),
        )
    db.execute(
        "INSERT INTO nv.admin(account_id,factor_phone,super) VALUES(%s,'+12025550199',true)",
        (admin,),
    )
    user(a)
    assert scalar("SELECT nv.me()") == a and not scalar("SELECT nv.is_admin()")
    assert not scalar("SELECT nv.can('super',true)")
    assert not scalar("SELECT has_table_privilege(current_user,'nv.admin','UPDATE')")
    assert not scalar(
        "SELECT has_table_privilege(current_user,'nv.security_event','DELETE')"
    )
    db.execute(
        "INSERT INTO nv.acceptance(account_id,policy) VALUES(nv.me(),%s)", (policy,)
    )
    db.execute(
        "INSERT INTO nv.patient(account_id,full_name,gender,language,medical,policy) VALUES(nv.me(),'Controlled test','Withheld','Withheld','{}',%s)",
        (policy,),
    )
    q = uuid4()
    db.execute(
        "INSERT INTO nv.questionnaire(owner,version,answers,operation,policy) VALUES(nv.me(),'symptoms-1','{}',%s,%s)",
        (q, policy),
    )
    test = uuid4()
    db.execute(
        "INSERT INTO nv.test_session(operation,owner,task,policy) VALUES(%s,nv.me(),'vowel',%s)",
        (test, policy),
    )
    user(b)
    assert not db.execute("SELECT FROM nv.patient WHERE account_id=%s", (a,)).fetchall()
    assert not db.execute(
        "SELECT FROM nv.questionnaire WHERE owner=%s", (a,)
    ).fetchall()
    assert not db.execute(
        "SELECT FROM nv.test_session WHERE operation=%s", (test,)
    ).fetchall()
    print(
        "PASS owner isolation, consented profile/questionnaire, test ownership, restricted grants"
    )
    user(admin)
    assert not scalar("SELECT nv.can('console')")
    assert not db.execute("SELECT FROM nv.patient WHERE account_id=%s", (a,)).fetchall()
    ch = uuid4()
    assert scalar("SELECT nv.begin_sms(%s,'admin',NULL,%s)", (ch, key()))
    assert scalar("SELECT nv.begin_sms(%s,'admin',NULL,%s)", (uuid4(), key())) is None
    for _ in range(5):
        assert scalar("SELECT nv.try_sms(%s,'admin')", (ch,))
    assert not scalar("SELECT nv.try_sms(%s,'admin')", (ch,))
    db.execute("RESET ROLE")
    db.execute(
        "UPDATE nv.sms_attempt SET started=now()-interval '6 minutes' WHERE challenge=%s",
        (ch,),
    )
    user(admin)
    assert not scalar("SELECT nv.finish_sms(%s,'admin',%s)", (ch, key()))
    # This fixture represents an independently verified factor at the DB boundary. No SMS is sent.
    db.execute("RESET ROLE")
    db.execute(
        "INSERT INTO nv.admin_session(digest,actor) VALUES(%s,%s)", (operator, admin)
    )
    user(admin, operator)
    assert scalar("SELECT nv.can('console')") and scalar("SELECT nv.can('super',true)")
    assert scalar("SELECT count(*) FROM nv.patient") == 1
    assert (
        scalar("SELECT nv.overview(CURRENT_DATE,CURRENT_DATE)")[
            "Tests started in range"
        ]
        == 1
    )
    db.execute("SELECT nv.change_setting('maintenance','on')")
    assert scalar("SELECT value FROM nv.setting WHERE name='maintenance'") == "on"
    assert (
        scalar(
            "SELECT count(*) FROM nv.security_event WHERE action='change_setting_maintenance'"
        )
        == 1
    )
    db.execute("RESET ROLE")
    db.execute(
        "UPDATE nv.admin_session SET issued=now()-interval '6 minutes' WHERE actor=%s",
        (admin,),
    )
    user(admin, operator)
    assert scalar("SELECT nv.can('console')") and not scalar(
        "SELECT nv.can('super',true)"
    )
    db.execute("RESET ROLE")
    db.execute("DELETE FROM nv.admin WHERE account_id=%s", (admin,))
    user(admin, operator)
    assert (
        not scalar("SELECT nv.can('console')")
        and not db.execute(
            "SELECT FROM nv.patient WHERE account_id=%s", (a,)
        ).fetchall()
    )
    print(
        "PASS MFA gate, cooldown, five-attempt cap, expiry, fresh factor, audit, immediate role revocation"
    )
    user(a)
    number = "+12025550198"
    ch = uuid4()
    assert scalar("SELECT nv.begin_sms(%s,'link',%s,%s)", (ch, number, key()))
    assert scalar("SELECT nv.try_sms(%s,'link')", (ch,))
    assert scalar("SELECT nv.finish_sms(%s,'link',%s)", (ch, key()))
    assert not scalar("SELECT nv.finish_sms(%s,'link',%s)", (ch, key()))
    db.execute("RESET ROLE")
    token = key()
    db.execute(
        "INSERT INTO nv.mobile_session(digest,subject) SELECT %s,subject FROM nv.mobile_identity WHERE phone=%s",
        (token, number),
    )
    db.execute("SET LOCAL ROLE nv_runtime")
    person = scalar("SELECT subject FROM nv.mobile_principal(%s)", (token,))
    db.execute(
        "SELECT set_config('nv.issuer','urn:neurovox:mobile',true),set_config('nv.subject',%s,true),set_config('nv.mobile',%s,true)",
        (str(person), token),
    )
    assert scalar("SELECT nv.me()") == a and not scalar("SELECT nv.is_admin()")
    db.execute("SELECT nv.logout_sessions()")
    assert scalar("SELECT nv.me()") is None
    print(
        "PASS verified-identity linking, one-use challenge, mobile identity resolution and logout"
    )


if __name__ == "__main__":
    run()
