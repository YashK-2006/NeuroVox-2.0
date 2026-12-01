"""Build an allowlisted Community Cloud checkout from the current app sources."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    ".": ["streamlit_app.py", "requirements.txt", ".gitignore"],
    ".streamlit": ["config.toml", "secrets.example.toml"],
    "accounts": ["__init__.py", "manage.py", "policy.py"],
    "accounts/workspace": [
        "__init__.py",
        "audio.py",
        "portal.py",
        "signin.py",
        "store.py",
        "private_media.js",
        "instrument_gateway.py",
        "gateway.css",
        "gateway.js",
        "gateway.html",
        "patient.py",
        "staff_access.py",
        "authenticator.js",
        "presentation.py",
        "surfaces.css",
        "console.py",
    ],
    "accounts/policies": ["terms.md", "privacy.md"],
    "accounts/migrations": [
        "001_accounts.sql",
        "002_record_access.sql",
        "003_storage_binding.sql",
        "004_identity.sql",
        "005_clinic.sql",
        "006_operations.sql",
        "007_review.sql",
        "008_governance.sql",
        "009_invitations.sql",
        "010_google_only.sql",
        "011_exclusive_console.sql",
        "012_patient_counts.sql",
    ],
    "docs/accounts": ["deployment.md", "runtime-iam.json"],
    "phase9": [
        "acoustics.py",
        "motor_demo.py",
        "ui_shell.py",
        "measure_definitions.json",
        "vowel.py",
        "vowel_model.json",
        "recording_trace.py",
        "study.py",
    ],
    "phase9/ui": [
        "workspace.html",
        "styleguide.html",
        "motion.js",
        "tokens.css",
        "shell.html",
        "header.html",
        "footer.html",
        "shell.css",
        "navigation.html",
        "player.js",
        "motor.js",
        "motor.css",
        "motor.html",
        "workspace.css",
        "workspace.js",
        "home.html",
        "editorial.css",
        "journey.css",
        "journey.js",
        "passage_guide.html",
        "figshare_panel.html",
    ],
    "static/neurovox": [
        "device.webp",
        "google-signin.svg",
        "voice-ribbon.svg",
        "guide.webp",
        "hero.webp",
        "lab-preview.webp",
        "listen.webp",
        "mobile.webp",
        "quiet.webp",
        "voice-film.mp4",
        "inter.woff2",
        "Inter-LICENSE.txt",
    ],
    "shortvoice": ["__init__.py", "acoustics.py"],
    "screening": [
        "duevoci.py",
        "figshare_inference.py",
        "features.py",
        "schema_v1.json",
        "figshare_model.json",
        "bigvsan_model.json",
    ],
    "neurovoz": ["__init__.py", "constants.py", "features.py", "inference.py", "motor_updrs.py"],
    "models/neurovoz": [
        "MaxAccuVocal.json",
        "MaxAccuVocal_UPDRS.json",
        "neurovoz_screening_v1.sha256",
    ],
    "results/neurovoz/tables": [
        "final_test_metrics.csv",
        "updrs_symptom_eval.csv",
        "train_nested_cv_results.csv",
    ],
    "reports/duevoci": ["evaluation.csv"],
    "reports/duevoci_three_cohort": ["DueVoci-v2.json", "evaluation.csv"],
    "reports/figshare_augmentation": ["evaluation.json", "quality.csv"],
    "reports/bigvsan_short": ["evaluation.json"],
    "reports/phase_08": ["intervals.csv", "paired_comparisons.csv"],
    "reports/italian_long_voice": ["performance.csv"],
    "reports/short_voice": ["performance.csv"],
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    dest = parser.parse_args().destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Choose an empty directory.")
    for folder, names in FILES.items():
        (dest / folder).mkdir(exist_ok=True, parents=True)
        for name in names:
            shutil.copyfile(ROOT / folder / name, dest / folder / name)
    print(f"Packaged {sum(map(len, FILES.values()))} runtime and operator files.")
