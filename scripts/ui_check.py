"""Build and test the shipped UI in a clean local Streamlit session."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase9.verify_session import test_workspace
from ui_browser import main

os.chdir(ROOT)
subprocess.run(
    ["scripts/ui_phase_check.sh"],
    env={**os.environ, "PYTHON": sys.executable},
    check=True,
)
with TemporaryDirectory() as dest:
    subprocess.run([sys.executable, "scripts/package_cloud.py", dest], check=True)
with test_workspace() as url:
    main(url, "after")
    subprocess.run([sys.executable, "scripts/ui_visual.py"], check=True)
    audit = subprocess.run(["node", "tools/ui/lighthouse.mjs", url])
    if audit.returncode:
        raise SystemExit("Lighthouse release gate failed. See Runtime Images/ui-overhaul/lighthouse.json for each route.")
