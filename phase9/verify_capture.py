"""Exercise browser permission and recording paths. Captured microphone audio stays in RAM."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from phase9.verify_browser import URL


def probe(pw, mode, wave):
    args = ["--use-fake-ui-for-media-stream"] if mode != "denied" else []
    if mode == "virtual":
        args.extend(
            [
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wave.resolve()}",
            ]
        )
    browser = pw.chromium.launch(channel="chrome", args=args)
    try:
        ctx = browser.new_context()
        page = ctx.new_page()
        if mode == "denied":
            cdp = ctx.new_cdp_session(page)
            context_id = cdp.send("Target.getTargetInfo")["targetInfo"][
                "browserContextId"
            ]
            cdp.send(
                "Browser.setPermission",
                {
                    "permission": {"name": "microphone"},
                    "setting": "denied",
                    "origin": URL,
                    "browserContextId": context_id,
                },
            )
        # Observe only track labels and readiness, never audio bytes.
        page.add_init_script("""const gum=navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia=async (opts)=>{const stream=await gum(opts);
        window.testTrack=stream.getAudioTracks()[0];return stream;};""")
        page.goto(URL)
        loc = page.locator
        expect(loc("#record")).to_be_visible(timeout=15000)
        loc("#record").click()
        if mode == "denied":
            expect(loc("#feedback")).to_contain_text(
                "permission was denied", timeout=12000
            )
            expect(loc("#upload")).to_be_enabled()
            return {"state": "denied handled", "upload_available": True}
        try:
            expect(loc("#status")).to_have_text("Recording", timeout=10000)
        except AssertionError:
            if mode == "virtual":
                raise
            return {
                "state": loc("#status").inner_text(),
                "detail": loc("#feedback").inner_text()
                or "Device permission request did not complete within 10 s",
            }
        page.wait_for_timeout(3100)
        expect(loc("#inputLevel")).to_be_visible()
        if mode == "virtual":
            expect(loc("#levelTip")).to_have_text("Picking up sound", timeout=4000)
            assert -60 < int(loc("#levelMeter").get_attribute("aria-valuenow")) <= 0
        label = page.evaluate("window.testTrack.label")
        timer = loc("#timer").inner_text()
        loc("#record").click()
        expect(loc("#status")).to_have_text("Ready", timeout=12000)
        expect(loc("#inputLevel")).to_be_hidden()
        expect(loc("#play")).to_be_enabled()
        assert page.evaluate("window.testTrack.readyState") == "ended"
        assert float(loc("#length").inner_text().split()[0]) > 1
        result = {
            "state": "captured",
            "device": label,
            "elapsed": timer,
            "duration": loc("#length").inner_text(),
            "track_released": True,
        }
        if mode == "virtual":
            loc("#analyze").click()
            expect(loc("#status")).to_have_text("Complete", timeout=12000)
            result["extraction"] = "complete"
        loc("#clear").click()
        expect(loc("#status")).to_have_text("Waiting")
        return result
    finally:
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["denied", "virtual", "physical"])
    parser.add_argument("wave", type=Path, nargs="?", default=Path("unused.wav"))
    args = parser.parse_args()
    with sync_playwright() as pw:
        print(json.dumps(probe(pw, args.mode, args.wave), indent=2))
