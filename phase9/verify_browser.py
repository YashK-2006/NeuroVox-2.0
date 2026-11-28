"""Browser checks against an already running local app. Audio fixtures stay in a temp directory."""

import argparse
import csv
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright

from phase9.test_acoustics import synthetic_vowel, wav

URL = "http://127.0.0.1:8509"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/phase_09/screenshots"


def browser_checks(engine, page, recording, temp, shots):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(URL)
    loc = page.locator

    def states(value):
        expect(loc("#status")).to_have_text(value, timeout=20000)

    expect(loc("#storyPage")).to_be_visible()
    expect(loc("#voicePage")).to_be_hidden()
    expect(loc("#storyRecordings")).to_have_text("5,875")
    assert loc("#peopleGrid i").count() == 42
    expect(loc("#signalFrequency")).to_be_visible()
    loc("#amplitudeButton").click()
    expect(loc("#signalAmplitude")).to_be_visible()
    expect(loc("#signalFrequency")).to_be_hidden()
    loc("#frequencyButton").click()
    loc("#journeyLink").click()
    expect(loc("#journeyTitle")).to_be_focused()
    loc(".story-timeline summary").nth(2).click()
    expect(loc(".story-timeline details").nth(2).locator("p")).to_be_visible()
    loc(".story-open").click()
    states("Waiting")
    expect(loc("#privacyNote")).to_be_visible()
    expect(loc("#csv")).to_be_hidden()
    expect(loc("#analyze")).to_be_disabled()
    expect(loc("#play")).to_be_disabled()
    # The compact header and the two top panels must share their intended rows.
    for el in ("#voiceNav", "#record", "#play"):
        assert page.locator(el).evaluate(
            "(e)=>getComputedStyle(e.closest('.glass')).backdropFilter.includes('blur') || getComputedStyle(e.closest('.glass')).webkitBackdropFilter?.includes('blur')"
        )

    def shot(name):
        if shots:
            page.screenshot(
                path=str(OUT / (engine + "_" + name + ".png")), animations="disabled"
            )

    shot("empty")
    loc("#file").set_input_files(recording)
    states("Ready")
    expect(loc("#recordingTraces")).to_be_visible()
    expect(loc("#segmentAudio")).to_be_visible()
    loc("#segmentAudio").evaluate("audio => audio.play()")
    loc("#play").click()
    expect(loc("#play")).to_have_attribute("aria-label", "Pause sample")
    expect(loc("#audio")).to_have_js_property("paused", False)
    expect(loc("#segmentAudio")).to_have_js_property("paused", True)
    page.wait_for_timeout(300)
    assert loc("#audio").evaluate("(e)=>e.currentTime") > 0
    expect(loc("#playhead")).to_be_visible()
    loc("#play").click()
    loc("#plus").click()
    expect(loc("#zoomreset")).to_have_text("2×")
    loc("#plot").hover()
    expect(loc("#hover")).to_be_visible()
    loc("#zoomreset").click()
    loc("#seek").focus()
    loc("#seek").press("ArrowRight")
    loc("#analyze").click()
    states("Complete")
    loc("#storyNav").click()
    expect(loc("#storyPage")).to_be_visible()
    page.go_back()
    expect(loc("#voicePage")).to_be_visible()
    states("Complete")
    loc("#viewResults").click()
    expect(loc("#measureTitle")).to_be_focused()
    expect(loc("#tiles")).to_contain_text("Variation in cycle length")
    assert len(loc("#measureRows tr").all()) == 13
    expect(loc("#tiles")).to_contain_text("HNR")
    expect(loc("#wavnote")).to_contain_text("Analyzed")
    loc("#plot").hover()
    loc("#title").hover()
    shot("analyzed")
    expect(loc("#full")).not_to_have_attribute("open", "")
    with page.expect_download() as download:
        loc("#csv").click()
    file = temp / f"{engine}-measurements.csv"
    download.value.save_as(file)
    values = list(csv.DictReader(file.open()))
    assert len(values) == 13 and float(values[0]["segment_end_s"]) > float(
        values[0]["segment_start_s"]
    )
    bounds = [int(values[0][key]) for key in ("start_sample", "end_sample")]
    assert loc("#segmentAudio").evaluate("""async (segment, [first, last]) => {
        const full = segment.closest('.wavepanel').querySelector('#audio');
        const pcm = async audio => new Int16Array(await (await fetch(audio.src)).arrayBuffer(), 44);
        const [whole, part] = await Promise.all([pcm(full), pcm(segment)]);
        return part.length === last - first && part.every((v, i) => v === whole[first + i]);
    }""", bounds)
    assert all(
        r["wav_sha256"] == hashlib.sha256(recording.read_bytes()).hexdigest()
        for r in values
    )
    loc("#full summary").click()
    expect(loc("#measureRows tr").first).to_be_visible()
    loc("#full summary").click()
    loc("details").filter(has=loc("#settings")).locator("summary").click()
    expect(loc("#settings")).to_contain_text("60–600")
    loc("details").filter(has=loc("#settings")).locator("summary").click()
    loc(".history summary").click()
    loc("#consent").check()
    loc("#save").click()
    expect(loc("#historyRows")).to_contain_text("first saved")
    loc("#forget").click()
    expect(loc("#historyRows")).to_be_empty()
    loc(".history summary").click()
    # Replace analyzed input; prior measured values and CSV must immediately disappear.
    for file, message in (
        ("silence.wav", "too low"),
        ("clipping.wav", "full scale"),
        ("noise.wav", "continuous voiced"),
        ("other-vowel.wav", "single sustained /a/"),
    ):
        loc("#file").set_input_files(temp / file)
        states("Retake")
        expect(loc("#play")).to_be_enabled()
        if file == "other-vowel.wav":
            expect(loc("#recordingTraces")).to_be_visible()
            expect(loc("#segmentPlayer label")).to_have_text("Candidate segment")
        else:
            expect(loc("#recordingTraces")).to_be_hidden()
            expect(loc("#segmentPlayer")).to_be_hidden()
        expect(loc("#analyze")).to_be_disabled()
        expect(loc("#csv")).to_be_hidden()
        expect(loc("#viewResults")).to_be_hidden()
        expect(loc("#full")).to_be_hidden()
        expect(loc("#record")).to_have_attribute("aria-label", "Record again")
        expect(loc("#feedback")).to_contain_text(message)
        if file == "silence.wav":
            shot("retake")
    loc("#file").set_input_files(temp / "invalid.wav")
    states("Retake")
    expect(loc("#feedback")).to_contain_text("not a WAV")
    expect(loc("#play")).to_be_disabled()
    loc("#clear").click()
    states("Waiting")
    loc("#studyNav").click()
    expect(loc("#title")).to_have_text("Study results")
    expect(loc("#cohorts")).to_contain_text("13 patients")
    expect(loc("#cohorts")).to_contain_text("4 patients")
    assert loc("#intervals tr").count() == 4
    shot("study")
    loc("#voiceNav").click()
    loc("#studyLink").click()
    expect(loc("#studyPage")).to_be_visible()
    loc("#brand").click()
    expect(loc("#storyPage")).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(250)
    for selector in (
        ".signal-card",
        ".people-card",
        ".story-scale",
        ".story-timeline",
        ".switch",
    ):
        bounds = loc(selector).bounding_box()
        assert bounds["x"] >= 0 and bounds["x"] + bounds["width"] <= 391
    loc("#voiceNav").click()
    expect(loc("#voicePage")).to_be_visible()
    panels = [
        loc(x).bounding_box()
        for x in (
            ".capture",
            ".wavepanel",
            ".resultgrid .panel:first-child",
            ".screening",
        )
    ]
    assert all(p["x"] >= 0 and p["x"] + p["width"] <= 391 for p in panels), panels
    assert all(
        a["y"] + a["height"] <= b["y"] + 1 for a, b in itertools.pairwise(panels)
    ), panels
    shot("phone_empty")
    for selector in ("#upload", "#play", "#plus"):
        bounds = loc(selector).bounding_box()
        assert min(bounds["width"], bounds["height"]) >= 44, (selector, bounds)
    loc("#file").set_input_files(recording)
    states("Ready")
    loc("#analyze").click()
    states("Complete")
    h = int(loc(".nv").bounding_box()["height"]) + 22
    page.set_viewport_size({"width": 390, "height": h})
    shot("phone_analyzed")
    loc("#clear").click()
    states("Waiting")
    assert not errors, errors
    return {
        "status": "passed",
        "measurements": len(values),
        "segment": [float(values[0][f"segment_{k}_s"]) for k in ("start", "end")],
        "desktop": [1440, 1050],
        "phone": [390, 844],
        "browser_errors": errors,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("recording", type=Path)
    p.add_argument("--engine", choices=["chrome", "webkit"], default="chrome")
    p.add_argument("--screenshots", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        tmp = Path(folder)
        (tmp / "other-vowel.wav").write_bytes(
            wav(synthetic_vowel(formants=(300, 800, 2300)))
        )
        (tmp / "invalid.wav").write_bytes(b"ordinary text")
        (tmp / "silence.wav").write_bytes(wav(np.zeros(32000)))
        (tmp / "clipping.wav").write_bytes(wav(np.tile([1.0, -1.0], 16000)))
        (tmp / "noise.wav").write_bytes(
            wav(np.random.default_rng(42).normal(0, 0.06, 32000))
        )
        browser = (
            pw.chromium.launch(channel="chrome")
            if args.engine == "chrome"
            else pw.webkit.launch()
        )
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 1050},
            reduced_motion="reduce",
            accept_downloads=True,
        )
        result = browser_checks(
            args.engine, ctx.new_page(), args.recording.resolve(), tmp, args.screenshots
        )
        result["browser_version"] = browser.version
        print(json.dumps(result, indent=2))
        browser.close()


if __name__ == "__main__":
    main()
