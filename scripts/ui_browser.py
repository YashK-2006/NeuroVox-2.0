"""Exercise the real Streamlit gateway and its scoped demo session without credentials."""

import argparse
import json
from ui_transitions import transitions
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase9.test_acoustics import synthetic_vowel, wav

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Runtime Images/ui-overhaul"
AXE = ROOT / "tools/ui/node_modules/axe-core/axe.min.js"
ROUTES = (
    "dashboard",
    "history",
    "guide",
    "voice",
    "study",
    "results",
    "story",
    "styleguide",
)
SIZES = ((1440, 900), (1024, 768), (768, 1024), (390, 844))


def inspect(page):
    return page.locator(".nv").evaluate("""root => {
      const bounds = el => {const r=el.getBoundingClientRect();return [r.x,r.y,r.width,r.height].map(Math.round)};
      const get = s => root.querySelector(s);
      const title=[...root.querySelectorAll('h1')].find(el=>el.checkVisibility());
      const h=getComputedStyle(title),f=get('.foot'), nav=get('.top');
      const content=get('.intro:not([hidden])') || get('main > section:not([hidden]),#storyPage:not([hidden])');
      return {bg:getComputedStyle(document.body).backgroundColor,
        footer:getComputedStyle(f).backgroundColor,header:bounds(nav),heading:[h.fontSize,h.fontWeight,h.color],
        content:bounds(content),bottom:Math.round(f.getBoundingClientRect().bottom),
        height:innerHeight,mainHeight:bounds(root)[3],
        overflow:document.documentElement.scrollWidth>innerWidth || root.scrollWidth>innerWidth,
        audio:root.querySelectorAll('audio[controls]').length};
    }""")


def audit(page):
    if not page.evaluate("typeof axe !== 'undefined'"):
        page.add_script_tag(path=AXE)
    return page.evaluate(
        """async()=> (await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21aa']}})).violations.filter(v=>['critical','serious'].includes(v.impact)).map(v=>[v.id,v.nodes.map(n=>n.target)])"""
    )


def main(url, stage):
    evidence = {}
    problems = []
    folder = OUT / stage
    folder.mkdir(parents=True, exist_ok=True)

    def snap(page, key):
        page.screenshot(path=folder / (key + ".jpg"), quality=78)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for width, height in SIZES:
            for motion in ("reduce", "no-preference"):
                prefix = f"{width}-{motion}-"
                context = browser.new_context(
                    viewport={"width": width, "height": height}, reduced_motion=motion
                )
                # Delay transport during the loading screenshot; the server still receives the real request.
                pending = []
                gate = {"hold": False}

                def relay(socket):
                    server = socket.connect_to_server()

                    def send(message):
                        if gate["hold"]:
                            pending.append((server, message))
                        else:
                            server.send(message)

                    socket.on_message(send)

                context.route_web_socket("**/_stcore/stream", relay)
                page = context.new_page()
                page.on("pageerror", lambda err: problems.append(str(err)))
                page.goto(url + "/?page=signin")
                google = page.get_by_role("button", name="Sign in with Google")
                expect(google).to_be_visible(timeout=20000)
                snap(page, prefix + "signin")
                if width == 1440 and motion == "reduce":
                    evidence["signin-axe"] = audit(page)
                entry = page.locator(".top").bounding_box()
                for policy in ("terms", "privacy", "admin-login"):
                    info = page.context.new_page()
                    info.goto(url + "/?page=" + policy)
                    expect(info.locator("h1").first).to_be_visible()
                    snap(info, prefix + policy)
                    if width == 1440 and motion == "reduce":
                        evidence[policy + "-axe"] = audit(info)
                    info.close()
                if width == 1440 and motion == "reduce":
                    google.focus()
                    page.keyboard.press("Enter")
                    expect(page.locator(".message")).to_contain_text(
                        "continue in demo mode"
                    )
                    snap(page, prefix + "signin-error")
                page.locator(".demo").click()
                expect(page.locator("#voicePage")).to_be_visible(timeout=20000)
                baseline = None
                for route in ROUTES:
                    page.evaluate("(r)=>location.hash=r", route)
                    expect(page.locator("#" + route + "Page")).to_be_visible(
                        timeout=10000
                    )
                    page.wait_for_timeout(550 if motion == "no-preference" else 60)
                    data = inspect(page)
                    key = prefix + route
                    snap(page, key)
                    evidence[key] = data
                    if not baseline:
                        baseline = data
                    assert abs(entry["height"] - data["header"][3]) <= 1
                    assert page.locator(".nv button:not([data-variant])").count() == 0

                    if (
                        data["bg"] != "rgb(8, 14, 22)"
                        or data["footer"] != data["bg"]
                        or data["overflow"]
                        or data["header"] != baseline["header"]
                        or data["audio"]
                        or data["heading"] != baseline["heading"]
                        or (
                            route != "story"
                            and data["content"][::2] != baseline["content"][::2]
                        )
                        or (
                            data["mainHeight"] <= height
                            and abs(data["bottom"] - height) > 1
                        )
                    ):
                        problems.append(key + " shell mismatch")
                    if width == 1440 and motion == "reduce":
                        evidence[route + "-axe"] = audit(page)
                if width == 390 and motion == "reduce":
                    menu = page.locator("#menu")
                    menu.click()
                    menu.focus()
                    page.keyboard.press("Shift+Tab")
                    expect(page.locator("#logoutNav")).to_be_focused()
                    page.keyboard.press("Escape")
                    expect(menu).to_be_focused()
                if width == 1440 and motion == "no-preference":
                    evidence["transitions"] = transitions(page, ROUTES)
                    for pair, measurement in evidence["transitions"].items():
                        if (
                            measurement["unstableShellFrames"]
                            or measurement["longTasksMs"]
                            or measurement["selected"] != pair.split(" → ")[1]
                        ):
                            problems.append(pair + " transition budget")
                page.evaluate("location.hash='voice'")
                expect(page.locator("#voicePage")).to_be_visible()

                def upload(content, filename):
                    page.locator("#file").set_input_files(
                        {"name": filename, "mimeType": "audio/wav", "buffer": content}
                    )

                upload(b"invalid", "invalid.wav")
                expect(page.locator("#feedback")).not_to_be_empty(timeout=20000)
                snap(page, prefix + "error")
                import numpy as np

                upload(wav(np.zeros(32000)), "silence-fixture.wav")
                expect(page.locator("#feedback")).to_contain_text("low", timeout=15000)
                snap(page, prefix + "quality-failed")
                if width == 1440 and motion == "reduce":
                    evidence["quality-failed-axe"] = audit(page)
                for index in (1, 2):
                    upload(wav(synthetic_vowel()), "acoustic-test-fixture.wav")
                    expect(page.locator("#analyze")).to_be_enabled(timeout=20000)
                    page.locator("#recordingTraces summary").click()
                    expect(page.locator("#pitchTrace")).to_be_visible()
                    controls = page.locator("#segmentPlayer .player")
                    expect(controls.get_by_role("button")).to_be_enabled()
                    if index == 1:
                        controls.get_by_role("button").click()
                        expect(page.locator("#segmentAudio")).to_have_js_property(
                            "paused", False
                        )
                    gate["hold"] = True
                    page.locator("#analyze").click()
                    expect(page.locator("#status")).to_have_text("Analyzing")
                    snap(page, prefix + "loading")
                    gate["hold"] = False
                    for server, message in pending:
                        server.send(message)
                    pending.clear()
                    expect(page.locator("#resultsPage")).to_be_visible(timeout=20000)
                    expect(page.locator("#motorReport")).to_contain_text("NeuroVoz UPDRS")
                    expect(page.locator("#motorReport")).to_contain_text("Explainable motor")
                    page.wait_for_timeout(460 if motion == "no-preference" else 80)
                    assert page.locator("#resultsTitle").bounding_box()["y"] >= 0, (
                        "Result opened below the score"
                    )
                    snap(page, prefix + "demo-result")
                    if width == 1440 and motion == "reduce":
                        evidence["demo-result-axe"] = audit(page)
                    page.evaluate("location.hash='history'")
                    expect(page.locator("#historyPage")).to_be_visible()
                    expect(page.locator("#motorHistory")).to_contain_text("NeuroVoz UPDRS")
                    snap(page, prefix + "history-" + str(index))
                    if width == 1440 and motion == "reduce":
                        evidence["history-" + str(index) + "-axe"] = audit(page)
                    if index == 1:
                        page.evaluate("location.hash='voice'")
                        page.locator("#clear").click()
                        if page.locator("#recordingTraces").evaluate("e=>e.open"):
                            page.locator("#recordingTraces").evaluate("e=>e.open=false")
                context.close()
        browser.close()
    problems += [
        k + " " + str(v) for k, v in evidence.items() if k.endswith("-axe") and v
    ]
    (OUT / "checks.json").write_text(
        json.dumps({"measurements": evidence, "failures": problems}, indent=2)
    )
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Passed {len(SIZES) * 2 * len(ROUTES)} workspace layout checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8595")
    parser.add_argument("--stage", default="after")
    args = parser.parse_args()
    main(args.url, args.stage)
