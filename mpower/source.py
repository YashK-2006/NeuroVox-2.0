"""Read-only Synapse access. Only aggregate permission/schema information is shareable."""

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from synapseclient import Synapse
from synapseclient.core.exceptions import SynapseAuthenticationError, SynapseHTTPError

from .cohort import COLUMNS, DEMO, FILE, ID, ITEMS, KEY, MDS, TIME, VOICE, read

BASE_URL = "https://repo-prod.prod.sagebase.org/repo/v1"
TABLES = {"voice": VOICE, "demographics": DEMO, "mds": MDS}
ROOT = Path(__file__).resolve().parents[1]


def private(path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Use a private directory outside the checkout for study data")
    return path


def connection(cache):
    syn = Synapse(cache_root_dir=str(cache), skip_checks=True)
    syn.login(silent=True)
    return syn


def public(endpoint):
    result = requests.get(BASE_URL + endpoint, timeout=30)
    result.raise_for_status()
    return result.json()


def access():
    with TemporaryDirectory() as tmp:
        try:
            syn = connection(tmp)
            status = "authenticated"
        except SynapseAuthenticationError:
            status, syn = "no authenticated Synapse session", None
        tables = {}
        for name, entity in TABLES.items():
            route = f"/entity/{entity}"
            info = public(route)
            fields = {
                x["name"]: x["columnType"] for x in public(route + "/column")["results"]
            }
            permissions = (
                syn.restGET(route + "/permissions")
                if syn
                else public(route + "/permissions")
            )
            required = COLUMNS.get(name, [KEY, ID, TIME, *ITEMS])
            tables[name] = {
                "id": entity,
                "name": info["name"],
                "fields": fields,
                "required_fields_verified": all(c in fields for c in required),
                "can_download": permissions["canDownload"],
                "can_view": permissions["canView"],
            }
        return {
            "checked_utc": datetime.now(UTC).isoformat(),
            "session": status,
            "tables": tables,
        }


def fetch_tables(dest):
    dest = private(dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    syn = connection(dest / "synapse-cache")
    for name, table in TABLES.items():
        path = dest / (name + ".csv")
        if path.exists():
            continue
        allowed = syn.restGET(f"/entity/{table}/permissions")["canDownload"]
        if not allowed:
            if name == "mds":
                continue
            raise PermissionError(f"Access not granted for {table}")
        cols = COLUMNS.get(name)
        if cols is None:
            cols = [KEY, ID, TIME] + [
                v["name"]
                for v in public(f"/entity/{table}/column")["results"]
                if v["name"].startswith("MDS-UPDRS")
            ]
        projection = ", ".join(f'"{c}"' for c in cols)
        try:
            result = syn.tableQuery(f"SELECT {projection} FROM {table}")
        except SynapseHTTPError as exc:
            if name == "mds" and getattr(exc.response, "status_code", None) in (
                401,
                403,
            ):
                continue
            raise
        pending = path.with_suffix(".partial")
        shutil.copyfile(result.filepath, pending)
        read(pending, [*cols, "ROW_ID"])
        os.replace(pending, path)


def remote_files(syn, rows):
    """Query only the current batch, and verify row/record/file joins before opening bytes."""
    row_ids = rows["ROW_ID"].astype(str)
    if not row_ids.str.fullmatch(r"\d+").all():
        raise ValueError("Invalid Synapse ROW_ID in voice export")
    sql = f'SELECT "{KEY}", "{FILE}" FROM {VOICE} WHERE ROW_ID IN ({",".join(row_ids)})'
    result = syn.tableQuery(sql)
    actual = read(result.filepath, [KEY, FILE])
    if actual[KEY].duplicated().any() or dict(zip(actual[KEY], actual[FILE])) != dict(
        zip(rows[KEY], rows[FILE])
    ):
        raise ValueError(
            "Synapse recording/handle mapping changed; refresh into a new work directory"
        )
    paths = syn.downloadTableColumns(result, [FILE])
    mapped = {str(k): Path(v) for k, v in paths.items() if v}
    expected = set(rows[FILE])
    if set(mapped) - expected or not all(p.is_file() for p in mapped.values()):
        raise OSError("Invalid local file mapping returned for the Synapse batch")
    missing = expected - set(mapped)
    if missing:
        # The bulk client omits failed handles. Count only confirmed missing files;
        # authorization failures and transient download failures must be retried.
        request = {
            "includeFileHandles": True,
            "includePreSignedURLs": False,
            "requestedFiles": [
                {
                    "fileHandleId": h,
                    "associateObjectId": VOICE,
                    "associateObjectType": "TableEntity",
                }
                for h in sorted(missing)
            ],
        }
        response = syn.restPOST(
            "/fileHandle/batch",
            body=json.dumps(request),
            endpoint=syn.fileHandleEndpoint,
        )
        failures = {
            str(r["fileHandleId"]): r.get("failureCode")
            for r in response["requestedFiles"]
        }
        if failures != dict.fromkeys(missing, "NOT_FOUND"):
            raise OSError("Incomplete Synapse batch; verify file access, then resume")
    return mapped


if __name__ == "__main__":
    print(json.dumps(access(), indent=2))
