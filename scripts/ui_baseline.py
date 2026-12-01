"""Capture the immutable prior UI using the same fixture and private screenshot folder."""

import io
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from playwright.sync_api import expect, sync_playwright

from ui_browser import OUT, ROOT, ROUTES, SIZES
from phase9.test_acoustics import synthetic_vowel, wav
import numpy as np


def run():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        revision = subprocess.check_output(["git", "archive", "99595c1"], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(revision)) as archive:
            archive.extractall(base, filter="data")
        # test_workspace resolves its server working directory from the baseline module.
        sys.path.insert(0, str(base))
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "ui_baseline_server", base / "phase9/verify_session.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with module.test_workspace() as url, sync_playwright() as pw:
            browser = pw.chromium.launch(channel="chrome")
            target = OUT / "before"
            target.mkdir(exist_ok=True, parents=True)
            for width, height in SIZES:
                for motion in ("reduce", "no-preference"):
                    context = browser.new_context(
                        viewport={"width": width, "height": height},
                        reduced_motion=motion,
                    )
                    page = context.new_page()
                    holding = []
                    queue = []

                    def attach(socket):
                        peer = socket.connect_to_server()
                        socket.on_message(
                            lambda msg: (
                                queue.append((peer, msg)) if holding else peer.send(msg)
                            )
                        )

                    context.route_web_socket("**/_stcore/stream", attach)

                    def shot(name):
                        page.screenshot(
                            path=target / f"{width}-{motion}-{name}.jpg", quality=78
                        )

                    for route in ("terms", "privacy", "admin-login"):
                        page.goto(url + "/?page=" + route)
                        expect(page.locator("h1").first).to_be_visible()
                        shot(route)
                    page.goto(url + "/?page=signin")
                    expect(page.locator(".google")).to_be_visible()
                    page.wait_for_timeout(600)
                    shot("signin")
                    page.locator(".demo").click()
                    expect(page.locator("#voicePage")).to_be_visible()
                    for route in ROUTES:
                        if route == "styleguide":
                            continue
                        page.evaluate("(r)=>location.hash=r", route)
                        expect(page.locator("#" + route + "Page")).to_be_visible()
                        page.wait_for_timeout(450)
                        shot(route)
                    page.evaluate("location.hash='voice'")

                    def upload(content, name):
                        page.locator("#file").set_input_files(
                            {"name": name, "mimeType": "audio/wav", "buffer": content}
                        )

                    upload(b"invalid", "invalid.wav")
                    expect(page.locator("#feedback")).not_to_be_empty(timeout=20000)
                    shot("error")
                    upload(wav(np.zeros(32000)), "silence-fixture.wav")
                    expect(page.locator("#feedback")).to_contain_text(
                        "low", timeout=20000
                    )
                    shot("quality-failed")
                    for count in (1, 2):
                        upload(wav(synthetic_vowel()), "acoustic-test-fixture.wav")
                        expect(page.locator("#analyze")).to_be_enabled(timeout=20000)
                        holding.append(True)
                        page.locator("#analyze").click()
                        expect(page.locator("#status")).to_have_text("Analyzing")
                        shot("loading")
                        holding.clear()
                        for peer, msg in queue:
                            peer.send(msg)
                        queue.clear()
                        expect(page.locator("#resultsPage")).to_be_visible(
                            timeout=20000
                        )
                        shot("demo-result")
                        page.evaluate("location.hash='history'")
                        expect(page.locator("#historyPage")).to_be_visible()
                        shot("history-" + str(count))
                        if count == 1:
                            page.evaluate("location.hash='voice'")
                            page.locator("#clear").click()
                    context.close()
            browser.close()


if __name__ == "__main__":
    run()
