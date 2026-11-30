"""Offline operator commands. Never expose the operator DSN to the Streamlit process."""

import argparse
import os
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from getpass import getpass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from psycopg.rows import dict_row

from .policy import documents
from .store import Setup, Store


def publish(db, settings):
    policy, missing = documents(settings)
    if missing:
        raise Setup("Configure " + ", ".join(missing))
    db.execute("SELECT pg_advisory_xact_lock(396682705)")
    existing = db.execute(
        "SELECT digest FROM nv.policy WHERE version=%s", (policy["version"],)
    ).fetchone()
    if existing and existing["digest"] != policy["digest"]:
        raise Setup("These documents changed. Assign a new policy version.")
    if not db.execute(
        "SELECT %s::date <= CURRENT_DATE AS ok", (policy["effective"],)
    ).fetchone()["ok"]:
        raise Setup("Activate on or after the effective date.")
    db.execute("UPDATE nv.policy SET current=false WHERE current")
    db.execute(
        """INSERT INTO nv.policy(digest,version,effective,terms,privacy,current)
                  VALUES(%s,%s,%s,%s,%s,true) ON CONFLICT(digest) DO UPDATE SET current=true""",
        tuple(
            policy[k] for k in ("digest", "version", "effective", "terms", "privacy")
        ),
    )
    db.execute(
        "UPDATE nv.policy SET staff_download=true,retention_options=%s WHERE digest=%s",
        (policy["retention_options"], policy["digest"]),
    )
    if policy["retention_options"]:
        db.execute(
            """INSERT INTO nv.setting VALUES('retention_days',%s) ON CONFLICT(name) DO UPDATE SET value=EXCLUDED.value
                   WHERE NOT nv.setting.value::integer=ANY(%s)""",
            (str(min(policy["retention_options"])), policy["retention_options"]),
        )
    else:
        db.execute("DELETE FROM nv.setting WHERE name='retention_days'")
    print("Active policy digest", policy["digest"])


def change_admin(db, subject, action):
    db.execute("SELECT pg_advisory_xact_lock(1062734)")
    row = db.execute(
        """SELECT id FROM nv.account WHERE issuer='https://accounts.google.com'
                       AND subject=%s AND active FOR UPDATE""",
        (subject,),
    ).fetchone()
    if not row:
        raise Setup("No active account matches this verified Google subject.")
    target = row["id"]
    if action == "revoke-admin":
        if (
            db.execute(
                "SELECT FROM nv.admin WHERE account_id=%s AND super", (target,)
            ).fetchone()
            and not db.execute(
                "SELECT FROM nv.admin a JOIN nv.account u ON u.id=a.account_id WHERE a.super AND u.active AND a.account_id<>%s",
                (target,),
            ).fetchone()
        ):
            raise Setup(
                "Provision another active super administrator before removing this role."
            )
        db.execute("DELETE FROM nv.admin WHERE account_id=%s", (target,))
    else:
        if action != "issue-codes":
            db.execute(
                """INSERT INTO nv.admin(account_id,super) VALUES(%s,%s)
                        ON CONFLICT(account_id) DO UPDATE SET super=nv.admin.super OR excluded.super""",
                (target, action == "grant-super"),
            )
        if not db.execute(
            "SELECT FROM nv.admin WHERE account_id=%s", (target,)
        ).fetchone():
            raise Setup("Staff access must already be assigned.")
        # Obtain a separately delivered high-entropy batch, never print or store plaintext.
        codes = getpass(
            "Paste eight distinct 32-character hex codes from the staff member’s private password manager (space-separated, hidden): "
        ).split()
        if (
            len(set(codes)) != 8
            or len(codes) != 8
            or not all(
                len(c) == 32 and all(x in "0123456789abcdef" for x in c) for c in codes
            )
        ):
            raise Setup("Use eight independently generated 128-bit codes.")
        db.execute("DELETE FROM nv.staff_code WHERE actor=%s", (target,))
        for code in codes:
            db.execute(
                "INSERT INTO nv.staff_code(actor,digest) VALUES(%s,%s)",
                (target, sha256(code.encode()).hexdigest()),
            )
    db.execute("DELETE FROM nv.admin_session WHERE actor=%s", (target,))
    db.execute("UPDATE nv.sms_attempt SET consumed=true WHERE actor=%s", (target,))
    db.execute(
        "INSERT INTO nv.security_event(resource,action,outcome) VALUES(%s,%s,'completed')",
        (target, "operator_" + action),
    )
    print("Role updated. Existing administrator proofs invalidated.")


def present_and_valid(client, obj, row):
    try:
        response = client.get_object(**obj)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise
    digest = sha256()
    with response["Body"] as body:
        for chunk in body.iter_chunks(chunk_size=262144):
            digest.update(chunk)
    if response["ContentLength"] != row["bytes"] or digest.hexdigest() != row["sha"]:
        raise Setup(
            "Integrity mismatch on a pending object. Investigate in private before removing it."
        )
    return True


def reconcile(db, store, apply):
    """Lock individual rows across S3 operations. Retry failures on the next run."""
    store.check_binding(db)
    client = store.s3()
    cutoff = datetime.now(UTC) - timedelta(hours=24)
    pending = db.execute(
        """SELECT id FROM nv.recording WHERE state='deleting'
                         OR expires_at<=now() OR (state='pending' AND updated < %s)""",
        (cutoff,),
    ).fetchall()
    counts = {"finalize": 0, "discard_pending": 0, "finish_delete": 0, "orphan": 0}
    for item in pending:
        with db.transaction():
            row = db.execute(
                """SELECT * FROM nv.recording WHERE id=%s AND
                (state='deleting' OR expires_at<=now() OR (state='pending' AND updated < %s)) FOR UPDATE SKIP LOCKED""",
                (item["id"], cutoff),
            ).fetchone()
            if not row:
                continue
            obj = store.object(row)
            if row["state"] == "deleting" or (
                row["expires_at"] and row["expires_at"] <= datetime.now(UTC)
            ):
                counts["finish_delete"] += 1
                if apply:
                    db.execute(
                        "INSERT INTO nv.withdrawn(owner,operation) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                        (row["owner"], row["operation"]),
                    )
                    db.execute(
                        "SELECT nv.event('cleanup_recording',%s,'completed')",
                        (row["id"],),
                    )
                    client.delete_object(**obj)
                    db.execute("DELETE FROM nv.recording WHERE id=%s", (row["id"],))
            elif present_and_valid(client, obj, row):
                if not db.execute(
                    "SELECT FROM nv.analysis WHERE recording=%s", (row["id"],)
                ).fetchone():
                    raise Setup(
                        "Pending object has no analysis. Investigate in private."
                    )
                counts["finalize"] += 1
                if apply:
                    db.execute(
                        "UPDATE nv.recording SET state='ready',updated=now() WHERE id=%s",
                        (row["id"],),
                    )
            else:
                counts["discard_pending"] += 1
                if apply:
                    db.execute("DELETE FROM nv.recording WHERE id=%s", (row["id"],))
    for group in client.get_paginator("list_objects_v2").paginate(
        **store.bucket(), Prefix="takes/"
    ):
        for obj in group.get("Contents", []):
            key = obj["Key"]
            if obj["LastModified"] >= cutoff:
                continue
            try:
                uid = UUID(key.removeprefix("takes/").removesuffix(".wav"))
            except ValueError:
                continue
            if key != f"takes/{uid}.wav":
                continue
            if not db.execute(
                "SELECT FROM nv.recording WHERE object_key=%s", (uid,)
            ).fetchone():
                counts["orphan"] += 1
                if apply:
                    client.delete_object(**store.bucket(), Key=key)
    print("Applied" if apply else "Dry run", counts)


def migrate(db):
    """Apply once under a database-owner lock, including upgrades from 001–003."""
    root = Path(__file__).with_name("migrations")
    with db.transaction():
        db.execute("SELECT pg_advisory_xact_lock(486193672)")
        db.execute("CREATE SCHEMA IF NOT EXISTS nv")
        db.execute("REVOKE ALL ON SCHEMA nv FROM PUBLIC")
        db.execute(
            "CREATE TABLE IF NOT EXISTS nv.migration(name text PRIMARY KEY,sha text NOT NULL,applied timestamptz DEFAULT now())"
        )
        legacy = {
            "001_accounts.sql": "SELECT to_regclass('nv.account') IS NOT NULL AND to_regclass('nv.recording') IS NOT NULL AS ok",
            "002_record_access.sql": "SELECT to_regprocedure('nv.me()') IS NOT NULL AND EXISTS(SELECT FROM pg_policies WHERE schemaname='nv' AND policyname='read_take') AS ok",
            "003_storage_binding.sql": "SELECT to_regclass('nv.storage_binding') IS NOT NULL AS ok",
        }
        for path in sorted(root.glob("*.sql")):
            sha = sha256(path.read_bytes()).hexdigest()
            old = db.execute(
                "SELECT sha FROM nv.migration WHERE name=%s", (path.name,)
            ).fetchone()
            if old:
                if old["sha"] != sha:
                    raise Setup("Previously applied migration changed: " + path.name)
                continue
            exists = (
                path.name in legacy and db.execute(legacy[path.name]).fetchone()["ok"]
            )
            if not exists:
                sql = path.read_text()
                sql = sql.split("BEGIN;", 1)[1].rsplit("COMMIT;", 1)[0]
                if path.name == "001_accounts.sql":
                    sql = sql.replace(
                        "CREATE SCHEMA nv;", "CREATE SCHEMA IF NOT EXISTS nv;"
                    )
                db.execute(sql)
            db.execute(
                "INSERT INTO nv.migration(name,sha) VALUES(%s,%s)", (path.name, sha)
            )
            print("Registered" if exists else "Applied", path.name)
        db.execute("REVOKE ALL ON nv.migration FROM nv_runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secrets", type=Path, default=Path(".streamlit/secrets.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate")
    commands.add_parser("check-runtime")
    commands.add_parser("activate-policy")
    for name in ("grant-admin", "grant-super", "revoke-admin", "issue-codes"):
        commands.add_parser(name).add_argument("--subject", required=True)
    commands.add_parser("reconcile").add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "migrate":
            dsn = os.environ.get("NV_OPERATOR_DSN")
            if not dsn:
                raise Setup("An authorized PostgreSQL owner connection is required.")
            with psycopg.connect(
                dsn, sslmode="verify-full", row_factory=dict_row
            ) as db:
                migrate(db)
            return
        with args.secrets.open("rb") as f:
            cfg = tomllib.load(f)
        store = Store(cfg["records"], None, documents(cfg["policy"])[0]["digest"])
        if args.command == "check-runtime":
            with store.tx() as db:
                store._current(db)
            store.s3()
            print(
                "Restricted database role, active policy, AWS principal and bucket safeguards checked."
            )
            return
        dsn = os.environ.get("NV_OPERATOR_DSN")
        if not dsn:
            raise Setup("Set NV_OPERATOR_DSN in the operator shell.")
        with psycopg.connect(
            dsn, sslmode="verify-full", row_factory=dict_row, autocommit=True
        ) as db:
            if args.command == "reconcile":
                reconcile(db, store, args.apply)
            else:
                with db.transaction():
                    if args.command == "activate-policy":
                        db.execute(
                            """INSERT INTO nv.storage_binding(bucket,aws_owner,region)
                                  VALUES(%s,%s,%s) ON CONFLICT DO NOTHING""",
                            (
                                store.cfg["bucket"],
                                str(store.cfg["bucket_owner"]),
                                store.cfg["region"],
                            ),
                        )
                        store.check_binding(db)
                        publish(db, cfg["policy"])
                    else:
                        change_admin(db, args.subject, args.command)
    except FileNotFoundError:
        sys.exit(
            f"Configuration file missing: {args.secrets}. Populate it using .streamlit/secrets.example.toml."
        )
    except KeyError as exc:
        sys.exit(
            f"Missing configuration field: {exc.args[0]}. Check the secrets example."
        )
    except Setup as exc:
        sys.exit(str(exc))
    except (
        OSError,
        ValueError,
        psycopg.Error,
        BotoCoreError,
        ClientError,
    ) as exc:
        sys.exit(
            f"Operation stopped ({type(exc).__name__}). Check private configuration, connectivity and permissions."
        )


if __name__ == "__main__":
    main()
