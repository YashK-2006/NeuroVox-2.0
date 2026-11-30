"""Trusted server repository. Every end-user operation resolves the verified identity again."""

import ssl
import time
from contextlib import contextmanager
from hashlib import sha256
from uuid import UUID

import boto3
import certifi
import psycopg
from botocore.config import Config
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


class Denied(Exception):
    pass


class Setup(Exception):
    pass


def title(value):
    value = value.strip()
    if not 1 <= len(value) <= 160:
        raise Denied("Enter a title of 1–160 characters.")
    return value


class Store:
    def __init__(self, settings, identity, digest):
        self.cfg = settings
        self.identity = identity
        self.digest = digest
        self.mfa_hash = ""

    @contextmanager
    def tx(self):
        params = conninfo_to_dict(self.cfg["dsn"])
        if params.get("sslrootcert") == "system":
            # Binary libpq can have different OpenSSL defaults from the host Python.
            params["sslrootcert"] = (
                ssl.get_default_verify_paths().cafile or certifi.where()
            )
        params.update(sslmode="verify-full", connect_timeout=6, client_encoding="UTF8")
        with psycopg.connect(
            **params,
            row_factory=dict_row,
            prepare_threshold=None,
        ) as db:
            role = db.execute("""SELECT current_user AS name, rolsuper OR rolcreaterole OR
                rolbypassrls OR rolcreatedb OR pg_has_role(current_user,'pg_write_all_data','MEMBER') OR
                EXISTS(SELECT FROM pg_auth_members WHERE member=pg_roles.oid) OR
                NOT (SELECT relrowsecurity FROM pg_class WHERE oid='nv.recording'::regclass) OR
                has_table_privilege('nv.admin','INSERT,UPDATE,DELETE') OR
                has_table_privilege('nv.policy','INSERT,UPDATE,DELETE') AS unsafe
                FROM pg_roles WHERE rolname=current_user""").fetchone()
            if role["name"] != "nv_runtime" or role["unsafe"]:
                raise Setup("Configure the restricted nv_runtime PostgreSQL role.")
            identity = self.identity or {}
            db.execute(
                "SELECT set_config('nv.issuer',%s,true),set_config('nv.subject',%s,true)",
                (identity.get("iss", ""), identity.get("sub", "")),
            )
            db.execute(
                "SELECT set_config('nv.mfa',%s,true)",
                (self.mfa_hash,),
            )
            db.execute("SET LOCAL TIME ZONE 'UTC'")
            db.execute(
                "SELECT set_config('nv.issued',%s,true)",
                (str(identity.get("issued", 0)),),
            )
            if identity:
                if (
                    identity.get("expires", float("inf")) <= time.time()
                    or not db.execute("SELECT nv.session_valid() AS ok").fetchone()[
                        "ok"
                    ]
                ):
                    raise Denied("This session has ended. Sign out and sign in again.")
                if identity["iss"] not in (
                    "https://accounts.google.com",
                    "urn:neurovox:staff",
                ):
                    raise Denied("Sign in with Google.")
            yield db

    def _current(self, db):
        db.execute("SELECT pg_advisory_xact_lock_shared(396682705)")
        record = db.execute(
            "SELECT digest FROM nv.policy WHERE current AND effective<=CURRENT_DATE"
        ).fetchone()
        if not record or record["digest"] != self.digest:
            raise Setup("The operator must activate the configured policy version.")

    def account(self, db, required=True):
        if not self.identity:
            raise Denied("Sign in first.")
        a = db.execute(
            """SELECT a.*, nv.is_admin() AS admin, nv.can('console') AS console,
            EXISTS(SELECT FROM nv.patient WHERE account_id=a.id) AS profiled,
            EXISTS(SELECT FROM nv.questionnaire WHERE owner=a.id) AS screened,
            EXISTS(SELECT FROM nv.acceptance WHERE account_id=a.id AND policy=%s) AS accepted,
            (SELECT p.version FROM nv.acceptance c JOIN nv.policy p ON p.digest=c.policy
             WHERE c.account_id=a.id ORDER BY c.accepted DESC LIMIT 1) AS accepted_version
            FROM nv.account a WHERE a.id=nv.me() OR (issuer=%s AND subject=%s)""",
            (self.digest, self.identity["iss"], self.identity["sub"]),
        ).fetchone()
        if a and not a["active"]:
            raise Denied("This account is inactive. Contact the operator.")
        if required and not a:
            raise Denied("Create your profile before using Voice Lab.")
        return a

    def accept(self, presented, checked):
        if not self.identity or checked is not True or presented != self.digest:
            raise Denied("Review and accept the current documents.")
        with self.tx() as db:
            self._current(db)
            i = self.identity
            if self.account(db, required=False) is None:
                db.execute(
                    """INSERT INTO nv.account(issuer,subject,email,display_name) VALUES(%s,%s,%s,%s)
                        ON CONFLICT(issuer,subject) DO NOTHING""",
                    (
                        i["iss"],
                        i["sub"],
                        i["email"],
                        (i["name"] or i["email"] or "NeuroVox member")[:120],
                    ),
                )
            a = self.account(db)
            db.execute(
                "INSERT INTO nv.acceptance(account_id,policy) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                (a["id"], presented),
            )

    def rename_profile(self, name):
        with self.tx() as db:
            db.execute(
                "UPDATE nv.account SET display_name=%s,updated=now() WHERE id=%s",
                (title(name)[:120], self.account(db)["id"]),
            )

    def check_binding(self, db):
        binding = db.execute(
            "SELECT bucket,aws_owner,region FROM nv.storage_binding WHERE singleton"
        ).fetchone()
        if not binding or (
            binding["bucket"],
            binding["aws_owner"],
            binding["region"],
        ) != (self.cfg["bucket"], str(self.cfg["bucket_owner"]), self.cfg["region"]):
            raise Setup(
                "The configured bucket does not match the database storage binding. Check policy activation and the bucket settings."
            )

    def s3(self):
        if not all(
            self.cfg.get(k)
            for k in (
                "region",
                "bucket",
                "bucket_owner",
                "iam_arn",
                "access_key_id",
                "secret_access_key",
            )
        ):
            raise Setup("Private recording storage is awaiting configuration.")
        with self.tx() as db:
            self.check_binding(db)
        cfg = self.cfg
        session = boto3.Session(
            aws_access_key_id=cfg["access_key_id"],
            aws_secret_access_key=cfg["secret_access_key"],
            region_name=cfg["region"],
        )
        config = Config(connect_timeout=5, read_timeout=30, retries={"max_attempts": 2})
        arn = session.client("sts", config=config).get_caller_identity()["Arn"]
        if arn != cfg["iam_arn"]:
            raise Setup("Unexpected AWS identity. Check records.iam_arn.")
        client = session.client("s3", config=config)
        args = self.bucket()
        flags = client.get_public_access_block(**args)["PublicAccessBlockConfiguration"]
        if not all(
            flags.get(k)
            for k in (
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            )
        ):
            raise Setup("Enable all four S3 Block Public Access settings.")
        if client.get_bucket_versioning(**args).get("Status"):
            raise Setup("Use a dedicated never-versioned recording bucket.")
        ownership = client.get_bucket_ownership_controls(**args)["OwnershipControls"][
            "Rules"
        ]
        if not any(
            rule.get("ObjectOwnership") == "BucketOwnerEnforced" for rule in ownership
        ):
            raise Setup("Set S3 Object Ownership to Bucket owner enforced.")
        return client

    def bucket(self):
        return {
            "Bucket": self.cfg["bucket"],
            "ExpectedBucketOwner": str(self.cfg["bucket_owner"]),
        }

    def object(self, row):
        return dict(**self.bucket(), Key="takes/" + str(row["object_key"]) + ".wav")

    def save(self, operation, name, blob, snap, source, analyzed, checked):
        if checked is not True or source not in ("microphone", "upload"):
            raise Denied("Confirm storage and administrator access before saving.")
        digest = sha256(blob).hexdigest()
        info = (
            operation,
            title(name),
            source,
            analyzed,
            snap["duration"],
            snap["rate"],
            digest,
            len(blob),
            self.digest,
            snap["quality"],
        )
        with self.tx() as db:
            self._current(db)
            a = self.account(db)
            if not (a["accepted"] and a["profiled"] and a["screened"]):
                raise Denied(
                    "Complete consent, your profile and the questionnaire before saving."
                )
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s::text,1))", (a["id"],)
            )
            if db.execute(
                "SELECT FROM nv.withdrawn WHERE owner=%s AND operation=%s",
                (a["id"], operation),
            ).fetchone():
                raise Denied("This take was deleted.")
            db.execute(
                """INSERT INTO nv.recording(owner,operation,title,source,analyzed,duration,rate,sha,bytes,consent,quality)
                       VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(owner,operation) DO NOTHING""",
                (a["id"], *info),
            )
            r = db.execute(
                "SELECT * FROM nv.recording WHERE owner=%s AND operation=%s FOR UPDATE",
                (a["id"], operation),
            ).fetchone()
            if r["sha"] != digest or r["state"] == "deleting":
                raise Denied("This save operation conflicts with an earlier request.")
            if r["state"] == "ready":
                return r["id"]
            db.execute(
                "INSERT INTO nv.analysis(recording,snapshot) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                (r["id"], Jsonb(snap)),
            )
        client = self.s3()
        with self.tx() as db:
            self._current(db)
            a = self.account(db)
            r = db.execute(
                "SELECT * FROM nv.recording WHERE id=%s AND owner=%s FOR UPDATE",
                (r["id"], a["id"]),
            ).fetchone()
            if not a["accepted"] or not r or r["state"] == "deleting":
                raise Denied("This save is no longer available.")
            if r["state"] == "pending":
                import base64

                client.put_object(
                    **self.object(r),
                    Body=blob,
                    ContentType="audio/wav",
                    ServerSideEncryption="AES256",
                    ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode(),
                )
                db.execute(
                    "UPDATE nv.recording SET state='ready',updated=now() WHERE id=%s",
                    (r["id"],),
                )
            return r["id"]

    def listing(
        self,
        administrative,
        search,
        start,
        end,
        quality,
        page,
        recovery=False,
        task="All",
    ):
        with self.tx() as db:
            a = self.account(db)
            if administrative and not a["admin"]:
                raise Denied("Administrator access required.")
            filters = [
                "r.state != 'ready'"
                if recovery and not administrative
                else "r.state='ready'"
            ]
            if not administrative:
                filters.append("r.owner=%s")
            args = [] if administrative else [a["id"]]
            if search:
                filters.append(
                    "(r.title ILIKE %s OR a.email ILIKE %s OR a.display_name ILIKE %s OR a.id::text ILIKE %s OR EXISTS(SELECT FROM nv.patient p WHERE p.account_id=a.id AND p.full_name ILIKE %s))"
                    if administrative
                    else "r.title ILIKE %s"
                )
                args += ["%" + search[:160] + "%"] * (5 if administrative else 1)
            if start:
                filters.append("(r.saved AT TIME ZONE 'UTC')::date >= %s")
                args.append(start)
            if end:
                filters.append("(r.saved AT TIME ZONE 'UTC')::date <= %s")
                args.append(end)
            if task in ("passage", "vowel"):
                filters.append(
                    "EXISTS(SELECT FROM nv.analysis aa WHERE aa.recording=r.id AND aa.snapshot->>'task'=%s)"
                )
                args.append(task)
            if quality:
                filters.append("r.quality=%s")
                args.append(quality)
            return db.execute(
                """SELECT r.id,r.title,r.duration,r.saved,r.state,r.quality,a.email
                FROM nv.recording r JOIN nv.account a ON a.id=r.owner WHERE """
                + " AND ".join(filters)
                + " ORDER BY r.saved DESC,r.id LIMIT 21 OFFSET %s",
                (*args, max(0, page) * 20),
            ).fetchall()

    def detail(self, rid, administrative=False, playback=False):
        rid = UUID(str(rid))
        with self.tx() as db:
            a = self.account(db)
            allowed = not administrative or a["admin"]
            row = None
            if allowed:
                row = db.execute(
                    """SELECT r.*,s.snapshot FROM nv.recording r JOIN nv.analysis s ON r.id=s.recording
                    WHERE r.id=%s AND r.state='ready' AND (%s OR r.owner=%s)""",
                    (rid, administrative, a["id"]),
                ).fetchone()
            if administrative:
                db.execute(
                    "INSERT INTO nv.access_event(actor,recording,kind,outcome) VALUES(%s,%s,%s,%s)",
                    (
                        a["id"],
                        rid,
                        "playback_requested" if playback else "inspect",
                        "authorized" if row else "denied",
                    ),
                )
        if not row:
            raise Denied("Recording unavailable for this account.")
        if playback:
            client = self.s3()
            with self.tx() as db:
                actor = self.account(db)
                if administrative and not actor["admin"]:
                    raise Denied("Administrator access required.")
                db.execute(
                    "SELECT pg_advisory_xact_lock_shared(hashtextextended(%s::text,0))",
                    (rid,),
                )
                live = db.execute(
                    "SELECT id FROM nv.recording WHERE id=%s AND state='ready' AND (%s OR owner=%s)",
                    (rid, administrative, actor["id"]),
                ).fetchone()
                if not live:
                    raise Denied("Recording unavailable.")
                response = client.get_object(**self.object(row))
                with response["Body"] as body:
                    blob = body.read(row["bytes"] + 1)
                if len(blob) != row["bytes"] or sha256(blob).hexdigest() != row["sha"]:
                    raise Setup("Audio integrity verification failed.")
                return row, blob
        return row

    def staff_download(self, rid):
        client = self.s3()
        with self.tx() as db:
            if not db.execute("SELECT nv.can_release(%s) AS ok", (rid,)).fetchone()[
                "ok"
            ]:
                raise Denied(
                    "Current permission and recording consent are required for download."
                )
            row = db.execute(
                "SELECT object_key FROM nv.recording WHERE id=%s AND state='ready'",
                (rid,),
            ).fetchone()
            if not row:
                raise Denied("Recording unavailable.")
            url = client.generate_presigned_url(
                "get_object",
                Params={
                    "Bucket": self.cfg["bucket"],
                    "Key": "takes/" + str(row["object_key"]) + ".wav",
                    "ResponseContentDisposition": "attachment; filename=recording.wav",
                },
                ExpiresIn=60,
            )
            db.execute(
                "SELECT nv.event('individual_audio_download',%s,'authorized')", (rid,)
            )
            return url

    def staff_delete(self, rid):
        with self.tx() as db:
            row = db.execute(
                "SELECT * FROM nv.admin_drop_take(%s,false)", (rid,)
            ).fetchone()
        client = self.s3()
        client.delete_object(**self.object(row))
        with self.tx() as db:
            db.execute("SELECT * FROM nv.admin_drop_take(%s,true)", (rid,))

    def rename(self, rid, name):
        with self.tx() as db:
            if not db.execute(
                "UPDATE nv.recording SET title=%s,updated=now() WHERE id=%s AND owner=%s AND state='ready'",
                (title(name), rid, self.account(db)["id"]),
            ).rowcount:
                raise Denied("Recording unavailable.")

    def delete(self, rid):
        with self.tx() as db:
            a = self.account(db)
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s::text,1))", (a["id"],)
            )
            db.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s::text,0))", (rid,)
            )
            row = db.execute(
                """UPDATE nv.recording SET state='deleting',updated=now()
                          WHERE id=%s AND owner=%s RETURNING operation""",
                (rid, a["id"]),
            ).fetchone()
            if not row:
                raise Denied("Recording unavailable.")
            db.execute(
                "INSERT INTO nv.withdrawn(owner,operation) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                (a["id"], row["operation"]),
            )
        client = self.s3()
        with self.tx() as db:
            r = db.execute(
                "SELECT * FROM nv.recording WHERE id=%s AND owner=%s AND state='deleting' FOR UPDATE",
                (rid, self.account(db)["id"]),
            ).fetchone()
            if r:
                client.delete_object(**self.object(r))
                db.execute("DELETE FROM nv.recording WHERE id=%s", (rid,))
