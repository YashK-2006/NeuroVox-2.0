#!/bin/sh
set -eu
PYTHON=${PYTHON:-.venv-phase9/bin/python}
"$PYTHON" -m ruff check --select E9,F63,F7,F82 streamlit_app.py accounts/workspace/instrument_gateway.py scripts/*ui*.py
for script in phase9/ui/*.js accounts/workspace/gateway.js; do
  node --input-type=module --check < "$script"
done
tools/ui/node_modules/.bin/tsc --noEmit --allowJs --checkJs --noImplicitAny false --skipLibCheck --target es2022 phase9/ui/motor.js phase9/ui/player.js phase9/ui/motion.js
"$PYTHON" -m unittest discover -s tests -p test_motor_demo.py
"$PYTHON" -m unittest phase9.test_acoustics
"$PYTHON" -m compileall -q streamlit_app.py accounts/workspace phase9
"$PYTHON" scripts/ui_assets.py
"$PYTHON" scripts/ui_contrast.py
"$PYTHON" scripts/ui_tokens.py
"$PYTHON" -m compileall -q scripts/ui_check.py scripts/ui_browser.py phase9/ui_shell.py
