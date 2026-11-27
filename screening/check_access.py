"""Inspect the public record and the anonymous listing, without requesting access."""

import hashlib
import json
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.error import HTTPError
from urllib.request import urlopen

RECORD = "13647600"
URL = "https://zenodo.org/records/" + RECORD
FILES = "https://zenodo.org/api/records/" + RECORD + "/files"


class RecordPage(HTMLParser):
    record = None

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "data-record":
                data = json.loads(value)
                if data.get("id") == RECORD:
                    self.record = data


def inspect():
    parser = RecordPage()
    with urlopen(URL, timeout=30) as response:
        parser.feed(response.read().decode())
    data = parser.record
    if not data:
        raise ValueError("Public record metadata not found")
    try:
        with urlopen(FILES, timeout=30) as response:
            status = response.status
            message = "File listing accessible"
    except HTTPError as error:
        status = error.code
        message = json.load(error).get("message", error.reason)
    terms = data["parent"]["access"]["settings"]["accept_conditions_text"]
    return {
        "observed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "url": URL,
        "doi": data["pids"]["doi"]["identifier"],
        "release_version_index": data["versions"]["index"],
        "published": data["metadata"]["publication_date"],
        "access": data["access"],
        "rights": data["metadata"]["rights"],
        "agreement_html_sha256": hashlib.sha256(terms.encode()).hexdigest(),
        "file_listing": {"url": FILES, "http_status": status, "message": message},
    }


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
