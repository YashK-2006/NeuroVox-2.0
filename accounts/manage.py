"""Offline operator commands. Never expose the operator DSN to the Streamlit process."""

import argparse
import os
import sys
import tomllib
from datetime import UTC, datetime, timedelta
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
    print("Active policy digest", policy["digest"])


def change_admin(db, subject, grant):
    row = db.execute(
        """SELECT id FROM nv.account WHERE issuer='https://accounts.google.com'
                        AND subject=%s AND active FOR UPDATE""",
        (subject,),
    ).fetchone()
    if not row:
        raise Setup("No active, verified Google account matches this subject.")
    if grant:
        db.execute(
            "INSERT INTO nv.admin(account_id) VALUES(%s) ON CONFLICT DO NOTHING",
            (row["id"],),
        )
    else:
        db.execute("DELETE FROM nv.admin WHERE account_id=%s", (row["id"],))
    print("Administrator role granted." if grant else "Administrator role revoked.")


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
                         OR (state='pending' AND updated < %s)""",
        (cutoff,),
    ).fetchall()
    counts = {"finalize": 0, "discard_pending": 0, "finish_delete": 0, "orphan": 0}
    for item in pending:
        with db.transaction():
            row = db.execute(
                """SELECT * FROM nv.recording WHERE id=%s AND
                (state='deleting' OR (state='pending' AND updated < %s)) FOR UPDATE SKIP LOCKED""",
                (item["id"], cutoff),
            ).fetchone()
            if not row:
                continue
            obj = store.object(row)
            if row["state"] == "deleting":
                counts["finish_delete"] += 1
                if apply:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--secrets", type=Path, default=Path(".streamlit/secrets.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-runtime")
    commands.add_parser("activate-policy")
    for name in ("grant-admin", "revoke-admin"):
        commands.add_parser(name).add_argument("--subject", required=True)
    commands.add_parser("reconcile").add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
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
                        change_admin(db, args.subject, args.command == "grant-admin")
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
