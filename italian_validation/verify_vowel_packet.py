"""Exercise the local packet in a disposable Chrome profile, without reviewing any take."""
import csv
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT=Path.home()/".local/share/neurovox/italian/blinded_va2_v1"


def verify():
    packet=ROOT/"review"
    with (ROOT/"crosswalk.csv").open() as f:
        private=list(csv.DictReader(f))
    forbidden={token.lower() for r in private for token in
               [r["speaker"],r["member"],Path(r["member"]).name,r["file_hash"]]}
    for path in packet.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix==".wav":
            data=path.read_bytes()
            # PCM container only, without comments, BWF or LIST metadata.
            at=12
            chunks=[]
            while at<len(data):
                name,size=struct.unpack_from("<4sI",data,at)
                chunks.append(name)
                at+=8+size+(size%2)
            assert chunks==[b"fmt ",b"data"] and at==len(data)
        else:
            data=path.read_bytes().lower()
            assert all(token.encode() not in data for token in forbidden)
            for token in (b"parkinson",b"diagnosis",b"healthy control",b"crosswalk",b"first_failure",b"model score"):
                assert token not in data
    with sync_playwright() as p, TemporaryDirectory() as tmp:
        browser=p.chromium.launch(channel="chrome",args=["--autoplay-policy=no-user-gesture-required"])
        page=browser.new_page(accept_downloads=True)
        page.goto((packet/"index.html").as_uri())
        errors=[]
        page.on("pageerror",lambda error:errors.append(str(error)))
        ids=[]
        for i in range(27):
            page.locator("#pick").select_option(str(i))
            ids.append(page.locator("#pick option:checked").inner_text().split(" · ")[1])
            page.wait_for_function("plot.complete && plot.naturalWidth > 0")
            page.evaluate("""async () => {
                const players=[...document.querySelectorAll('audio')];
                await Promise.all(players.map(a=>a.play()));
            }""")
            page.wait_for_function("[...document.querySelectorAll('audio')].every(a=>a.currentTime>0 && !a.error)")
            page.evaluate("document.querySelectorAll('audio').forEach(a=>a.pause())")
            assert all(page.locator("#"+f).input_value()=="" for f in ("full_a","segment_capture","pulse_adequacy","reason"))
        assert len(set(ids))==27
        with page.expect_download() as event:
            page.get_by_text("Export review CSV",exact=True).click()
        path=Path(tmp)/"export.csv"
        event.value.save_as(path)
        with path.open() as f, (packet/"blank_review.csv").open() as blank:
            assert list(csv.reader(f))==list(csv.reader(blank))
        # Verify resume in this throwaway profile using a note only.
        page.locator("#reason").fill("temporary browser persistence test")
        page.reload()
        assert page.locator("#reason").input_value()=="temporary browser persistence test"
        assert not errors
        browser.close()
    print("Passed: 27 unique IDs, 54 playable WAVs, 27 plots, blank CSV export, note persistence and blind-file checks.")


if __name__=="__main__":
    verify()
