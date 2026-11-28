"""Run browser and microphone checks against an isolated anonymous workspace."""

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


@contextmanager
def test_workspace():
    with TemporaryDirectory() as folder:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = dict(os.environ, NEUROVOX_FIGSHARE_RESEARCH="0")
        env.pop("PHASE8_UNLOCK", None)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "streamlit_app.py",
                "--server.address=127.0.0.1",
                f"--secrets.files={folder}/isolated.toml",
                f"--server.port={port}",
                "--server.headless=true",
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            stdout=subprocess.DEVNULL,
        )
        try:
            for _ in range(60):
                try:
                    with urlopen(url + "/_stcore/health", timeout=1):
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Test workspace failed to start")
            yield url
        finally:
            proc.terminate()
            proc.wait(timeout=10)
