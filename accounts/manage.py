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
from .workspace.store import Setup, Store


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


def provision_staff(db, cfg):
    from argon2 import Type, extract_parameters

    from .workspace.staff_access import EMAIL, ISSUER, seed

    verifier = cfg.get("initial_password_hash", "")
    try:
        params = extract_parameters(verifier)
    except ValueError:
        raise Setup(
            "Supply a private Argon2id hash of the approved temporary application password."
        ) from None
    if (
        not seed(cfg)
        or params.type != Type.ID
        or params.memory_cost < 19456
        or params.time_cost < 2
    ):
        raise Setup(
            "A strong Argon2id verifier and a privately enrolled authenticator seed are required."
        )
    db.execute("SELECT pg_advisory_xact_lock(1062734)")
    row = db.execute(
        """INSERT INTO nv.account(issuer,subject,email,display_name) VALUES(%s,%s,%s,'NeuroVox operator')
                     ON CONFLICT(issuer,subject) DO UPDATE SET email=excluded.email RETURNING id""",
        (ISSUER, EMAIL, EMAIL),
    ).fetchone()
    db.execute(
        "INSERT INTO nv.admin(account_id,super) VALUES(%s,true) ON CONFLICT DO NOTHING",
        (row["id"],),
    )
    db.execute(
        "INSERT INTO nv.console_owner(actor,password_hash) VALUES(%s,%s) ON CONFLICT DO NOTHING",
        (row["id"], verifier),
    )
    print(
        "Exclusive console identity provisioned. Existing password rotation is preserved."
    )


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
    commands.add_parser("provision-staff")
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
        if args.command == "provision-staff":
            if not os.environ.get("NV_OPERATOR_DSN"):
                raise Setup("Set NV_OPERATOR_DSN in the operator shell.")
            with psycopg.connect(
                os.environ["NV_OPERATOR_DSN"],
                sslmode="verify-full",
                row_factory=dict_row,
            ) as db:
                provision_staff(db, cfg.get("staff", {}))
            return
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
                        if all(
                            store.cfg.get(k)
                            for k in ("bucket", "bucket_owner", "region")
                        ):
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
