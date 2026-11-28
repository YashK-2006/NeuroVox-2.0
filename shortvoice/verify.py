"""Regression and integrity checks against real clips and controlled fixtures."""

import io
import json
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from parselmouth import PraatError

from mpower.cohort import ID, split
from phase9.acoustics import Retake, Sample, measure, prepare
from shortvoice.acoustics import CORE, UNITS, extract, track
from shortvoice.common import PRIVATE, PUBLIC, save, setup
from shortvoice.extraction import sample_for
from shortvoice.inventory import signal_id
from shortvoice.model import load, scorable, scores


def run():
    setup()
    d, _emb = load()
    manifest = pd.read_csv(PRIVATE / "speaker_split.csv")
    shuffled = manifest.sample(frac=1, random_state=177).rename(columns={"speaker": ID})
    rebuilt = split(shuffled[[ID, "group"]]).rename(columns={ID: "speaker"})
    pd.testing.assert_frame_equal(manifest, rebuilt.reset_index(drop=True))
    assert not d.duplicated(["speaker", "take"]).any()
    assert d.groupby("speaker").partition.nunique().eq(1).all()
    assert d["clip"].nunique() == len(d) and d.speaker.nunique() == len(manifest)
    test = d.query("partition=='test'")
    pred = pd.read_csv(
        PRIVATE / "test_predictions.csv", converters={k: float for k in ("A", "B")}
    )
    assert test["clip"].tolist() == pred["clip"].tolist()
    bundle = joblib.load(PRIVATE / "frozen.joblib")
    for arm in ("A", "B"):
        k = bundle[arm]
        out = scores(test, k["pipeline"], k["features"], arm)
        np.testing.assert_array_equal(out.to_numpy(), pred[arm].to_numpy())
        assert not scorable(
            test[k["features"]].head(1) * np.nan, k["features"], arm
        ).any()
    row = d.query("partition=='train'").sort_values("voiced_s").iloc[0]
    s = sample_for(row["clip"])
    tracking = track(s)
    bounds = tracking[2]
    x, _ = extract(s, tracking)
    assert x["used_s"] < 0.70 and np.isfinite(x["Pitch"])
    try:
        prepare(s)
    except Retake:
        pass
    else:
        raise AssertionError("Live short-clip rule changed")
    for f in measure(s, bounds)["rows"]:
        if f["value"] is not None:
            np.testing.assert_equal(x[f["name"]], f["value"])
    with patch("shortvoice.acoustics.measure", side_effect=PraatError("fixture")):
        fallback, _ = extract(s, tracking)
    for name in UNITS:
        np.testing.assert_allclose(x[name], fallback[name], atol=1e-12, rtol=1e-12)
    # Force one real Praat command to fail; the remaining features must survive.
    from shortvoice import acoustics

    original = acoustics.call

    def missing(obj, cmd, *params):
        if cmd == "Get jitter (local)":
            raise PraatError("fixture failure")
        if cmd == "Get shimmer (local)":
            return 0.0
        return original(obj, cmd, *params)

    with (
        patch("shortvoice.acoustics.measure", side_effect=PraatError("fixture")),
        patch("shortvoice.acoustics.call", side_effect=missing),
    ):
        partial, _ = extract(s, tracking)
    assert np.isnan(partial["Jitter"]) and "PraatError" in partial["Jitter_reason"]
    assert (
        partial["Shimmer"] == 0
        and not partial["Shimmer_reason"]
        and np.isfinite(partial["HNR"])
    )
    silent, _ = extract(Sample(np.zeros_like(s.mono), s.rate, 0.0, "fixture"))
    assert all(np.isnan(silent[name]) for name in CORE) and silent["pulses"] == 0
    # PCM samples with different valid containers must map to the same signal.
    ids = []
    files = []
    for container in ["WAV", "WAVEX"]:
        buf = io.BytesIO()
        sf.write(buf, s.mono, s.rate, format=container, subtype="PCM_16")
        files.append(buf.getvalue())
        buf.seek(0)
        y, sr = sf.read(buf, always_2d=True)
        ids.append(signal_id(sr, y.shape[1], y))
    assert files[0] != files[1] and ids[0] == ids[1]
    count = pd.read_csv(PUBLIC / "performance.csv")
    assert (
        count.HC_scored + count.PD_scored == count.tp + count.tn + count.fp + count.fn
    ).all()
    assert np.isclose(
        json.loads((PUBLIC / "encoder.json").read_text())[
            "batch_alone_max_abs_difference"
        ],
        0,
    )
    save(
        PUBLIC / "verification.json",
        {
            "split_deterministic": True,
            "participant_isolation": True,
            "real_app_measurement_parity": True,
            "live_short_retake": True,
            "independent_feature_failures": True,
            "valid_zero_preserved": True,
            "silence_unscorable": True,
            "wav_header_dedup": True,
            "reloaded_test_predictions_exact": True,
            "score_counts_reconcile": True,
            "holdout_unlock": "unset",
            "training_overlap_with_test": 0,
            "explanation_reconstruction_error": json.loads(
                (PUBLIC / "explanation.json").read_text()
            )["error"],
        },
    )


if __name__ == "__main__":
    run()
