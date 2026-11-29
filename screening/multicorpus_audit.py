"""Supplementary historical transfer, recording provenance and cohort flow."""

from io import BytesIO

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from screening.multicorpus import (
    FIELDS,
    OUT,
    PRIVATE,
    PUBLIC,
    audio,
    digest,
    evaluate,
    fit,
    save_json,
)


def main():
    d = pd.read_csv(OUT / "measurements.csv")
    recorded = {}
    for corpus, path, key, hashcol in [
        ("Italian", "italian/long_voice_v1/manifest.csv", "member", "file_hash"),
        ("Figshare", "figshare-only/v1/features_and_split.csv", "member", "sha256"),
        ("PC-GITA", "short-voice/run/eligible.csv", "member", "file_sha256"),
    ]:
        recorded[corpus] = pd.read_csv(PRIVATE / path).set_index(key)[hashcol].to_dict()
    # Gain- and sampling-rate-insensitive correlation screen for time-aligned copies.
    sketches = []
    for r in d.itertuples():
        blob = audio(r)
        assert digest(blob) == recorded[r.corpus][r.member]
        signal, _ = sf.read(BytesIO(blob), always_2d=True)
        sketch = resample(signal.mean(axis=1), 1024)
        sketch -= sketch.mean()
        sketches.append(sketch / np.linalg.norm(sketch))
    similarity = np.abs(np.asarray(sketches) @ np.asarray(sketches).T)
    duration = d.duration.to_numpy()
    comparable = np.triu(np.abs(duration[:, None] - duration) < 0.025, 1)
    matches = comparable & (similarity > 0.98)
    save_json(
        PUBLIC / "copy_audit.json",
        {
            "verified_source_hashes": len(d),
            "exact_duplicate_signals": d.decoded_hash.duplicated().sum(),
            "duration_matched_pairs": comparable.sum(),
            "similarity_matches": matches.sum(),
        },
    )
    assert not matches.any(), "Investigate possible re-encoded copies"
    app = d[d.corpus != "PC-GITA"]
    results = {}
    for source, train in app.query("partition=='train' and reason=='usable'").groupby(
        "corpus"
    ):
        test = app[
            (app.corpus != source) & (app.partition == "test") & app.primary
        ].copy()
        pipe = fit(make_pipeline(StandardScaler(), LogisticRegression()), train, FIELDS)
        good = test.reason.eq("usable")
        test.loc[good, "score"] = pipe.predict_proba(test.loc[good, FIELDS])[:, 1]
        prior = (
            app[(app.corpus == source) & (app.partition == "train")]
            .drop_duplicates("speaker")
            .y.mean()
        )
        results[source + " to " + test.corpus.iloc[0]] = evaluate(
            test, 0.5, int(prior > 0.5)
        )
    save_json(PUBLIC / "transfer.json", results)
    rows = []
    for keys, x in d.groupby(["corpus", "partition", "group"]):
        q = x[x.reason == "usable"]
        rows.append(
            [
                *keys,
                len(x),
                x.speaker.nunique(),
                len(q),
                q.speaker.nunique(),
                int(x.primary.sum()),
                int(q.primary.sum()),
            ]
        )
    pd.DataFrame(
        rows,
        columns=[
            "corpus",
            "split",
            "class",
            "eligible_takes",
            "eligible_people",
            "measurable_takes",
            "measurable_people",
            "designated_takes",
            "scored_designated",
        ],
    ).to_csv(PUBLIC / "cohort_flow.csv", index=False)


if __name__ == "__main__":
    main()
