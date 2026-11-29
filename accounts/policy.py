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
    text = {
        k: (Path(__file__).parent / "policies" / f"{k}.md")
        .read_text()
        .format_map(
            {
                key: value or f"[operator configuration required: {key}]"
                for key, value in fields.items()
            }
        )
        for k in ("terms", "privacy")
    }
    digest = hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest()
    return dict(**fields, **text, digest=digest), missing
