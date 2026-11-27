"""Compare the browser-exported Phase 9 measurements and the training vector on one WAV."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from playwright.sync_api import expect, sync_playwright

from screening.features import FIELDS, INPUTS, extract, vector


def verify(wav, url):
    raw = wav.read_bytes()
    result, training = extract(raw)
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(accept_downloads=True)
        page.goto(url.split("#", 1)[0] + "#voice")
        expect(page.locator("#status")).to_have_text("Waiting")
        page.locator("#file").set_input_files(wav)
        expect(page.locator("#status")).to_have_text("Ready", timeout=20000)
        page.locator("#analyze").click()
        expect(page.locator("#status")).to_have_text("Complete", timeout=20000)
        expect(page.locator(".screening h2")).to_have_text("Screening unavailable")
        page.locator("#full summary").click()
        with page.expect_download() as download:
            page.locator("#csv").click()
        path = Path(tmp) / "live.csv"
        download.value.save_as(path)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(FIELDS)
        live = []
        for r in rows:
            assert (int(r["start_sample"]), int(r["end_sample"])) == (
                result["start_sample"],
                result["end_sample"],
            )
            assert r["wav_sha256"] == hashlib.sha256(raw).hexdigest()
            live.append(
                {
                    "name": r["measurement"],
                    "unit": r["unit"],
                    "value": None if r["value"] == "Unavailable" else float(r["value"]),
                }
            )
        assert live == result["rows"]
        np.testing.assert_array_equal(
            vector({"rows": live}).view("uint64"), training.view("uint64")
        )
        page.locator("#clear").click()
        expect(page.locator("#status")).to_have_text("Waiting")
        browser.close()
    return {
        "reference_wav_sha256": result["wav_sha256"],
        "segment_sample_bounds": [result["start_sample"], result["end_sample"]],
        "measurement_rows_equal": len(live),
        "bit_identical_model_inputs": len(INPUTS),
        "browser_version": browser.version,
        "app_result": "Screening unavailable",
        "classification_performed": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8509")
    args = parser.parse_args()
    if "PHASE8_UNLOCK" in os.environ:
        parser.error("PHASE8_UNLOCK must be unset")
    print(json.dumps(verify(args.wav, args.url), indent=2))
