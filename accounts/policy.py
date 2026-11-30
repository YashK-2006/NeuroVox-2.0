import hashlib
import json
from datetime import date
from pathlib import Path

DISCLOSURE = (
    "When you save a recording, NeuroVox stores the audio and its acoustic "
    "measurements in your account history. Authorized NeuroVox administrators "
    "can access and listen to every saved recording."
)
FIELDS = ("version", "effective", "operator", "contact", "audit_retention", "backups")


def documents(settings):
    fields = {k: str(settings.get(k, "")).strip() for k in FIELDS}
    for key, value in fields.items():
        if value.startswith("<") and value.endswith(">"):
            fields[key] = ""
    missing = [f"policy.{k}" for k, v in fields.items() if not v]
    if fields["effective"]:
        try:
            date.fromisoformat(fields["effective"])
        except ValueError:
            missing.append("policy.effective (use YYYY-MM-DD)")
    options = settings.get("retention_options_days", [])
    if not isinstance(options, list) or not all(
        type(v) is int and 1 <= v <= 99999 for v in options
    ):
        missing.append("policy.retention_options_days")
        options = []
    fields["retention_statement"] = (
        "The approved automatic retention periods for new recordings are "
        + ", ".join(map(str, sorted(set(options))))
        + " days. The active period is shown before recording."
        if options
        else "No automatic recording expiry period has been approved."
    )
    text = {
        k: (Path(__file__).parent / "policies" / f"{k}.md")
        .read_text()
        .format_map(
            {
                key: value or "[pending operator approval]"
                for key, value in fields.items()
            }
        )
        for k in ("terms", "privacy")
    }
    digest = hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest()
    return dict(
        **fields, **text, digest=digest, retention_options=sorted(set(options))
    ), missing
