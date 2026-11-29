"""External comparison of frozen Figshare models on an authorized mPower export."""

import argparse
import json
import os
import time
from io import BytesIO
from pathlib import Path

import av
import joblib
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf

from augmentation.bigvsan_short import DATA, FIELDS, OUT, PRIVATE, ROOT, measure, sha
from phase9.acoustics import Retake
from mpower.audio import pcm_wav
from mpower.cohort import DX, FILE, ID, KEY, TIME, read
from mpower.source import connection, remote_files

REPORT = ROOT / "reports/mpower_bigvsan"
WORK = PRIVATE / "mpower-bigvsan-v1"
HASHES = {
    "A": "f57bb79653d977f6f22ec3a201b516b7edb11f7d87daf0d098878a4e068e2a4d",
    "C": "25c9f07fa843dac02469f37af757787e8e82db3095499df63272b6d49669b4e2",
}


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda n: n.item())
    )


def scores(models, wav):
    row = measure(wav)
    if row["reason"]:
        raise Retake(row["reason"])
    x = pd.DataFrame([row])[FIELDS]
    return {m: float(pipe.predict_proba(x)[0, 1]) for m, pipe in models.items()}


def replay():
    models = {}
    for m, h in HASHES.items():
        path = OUT / (m + ".joblib")
        assert sha(path.read_bytes()) == h
        pipe = joblib.load(path)
        assert list(pipe.feature_names_in_) == FIELDS and list(pipe.classes_) == [
            False,
            True,
        ]
        assert list(pipe.named_steps) == ["standardscaler", "logisticregression"]
        models[m] = pipe
    old = pd.read_csv(OUT / "held_out.csv").query("partition=='test'").copy()
    assert len(old) == old.speaker.nunique() == 24
    actual = pd.DataFrame(
        [scores(models, (DATA / p).read_bytes()) for p in old.path], index=old.index
    )
    error = (actual - old[["A", "C"]]).abs().max()
    assert (
        error.max() < 1e-12
        and ((actual >= 0.5) == (old[["A", "C"]] >= 0.5)).all().all()
    )
    correct = (actual >= 0.5).eq(old.group.eq("PD"), axis=0).sum()
    assert (
        correct.tolist() == [13, 13] and ((actual.A >= 0.5) == (actual.C >= 0.5)).all()
    )
    save(
        REPORT / "replay.json",
        dict(
            verified_speakers=24,
            correct=correct.to_dict(),
            identical_decisions=24,
            max_score_error=error.to_dict(),
            models_sha256=HASHES,
            feature_order=FIELDS,
            threshold=0.5,
            protocol_sha256=sha((REPORT / "protocol.md").read_bytes()),
        ),
    )
    return models


def label(values):
    v = set(values.str.lower())
    yes, no = bool(v & {"true", "yes", "1"}), bool(v & {"false", "no", "0"})
    if yes and no:
        return "conflict"
    if any("declin" in s or "prefer not" in s for s in v):
        return "declined"
    if "" in v:
        return "missing"
    if v - {"true", "yes", "1", "false", "no", "0"}:
        return "unknown"
    return "PD" if yes else "HC"


def attempts(source):
    voice = read(source / "voice.csv", [ID, KEY, TIME, FILE]).drop_duplicates()
    survey = read(source / "demographics.csv", [ID, DX])
    labels = survey[survey[ID] != ""].groupby(ID)[DX].agg(label)
    voice["group"] = voice[ID].map(labels).fillna("missing_survey")
    valid = voice[voice.group.isin(["PD", "HC"])].copy()
    stamp = valid[TIME]
    epoch = stamp.str.fullmatch(r"-?\d{11,14}")
    valid["stamp"] = pd.to_datetime(
        stamp.mask(epoch), utc=True, format="ISO8601", errors="coerce"
    ).where(
        ~epoch,
        pd.to_datetime(
            pd.to_numeric(stamp.where(epoch), errors="coerce"), unit="ms", utc=True
        ),
    )
    if (
        valid.stamp.isna().any()
        or valid[KEY].eq("").any()
        or valid[KEY].duplicated().any()
    ):
        raise ValueError("Resolve missing or conflicting attempt ordering metadata")
    flow = dict(
        voice_rows=len(voice),
        missing_voice_id_rows=int(voice[ID].eq("").sum()),
        survey_people=labels.value_counts().to_dict(),
        voice_people=voice[voice[ID] != ""].groupby("group")[ID].nunique().to_dict(),
        voice_recordings=voice.group.value_counts().to_dict(),
    )
    print(json.dumps(flow), flush=True)
    save(REPORT / "cohort_flow.json", flow)
    valid["day"] = valid.stamp.dt.date
    selected = valid.sort_values(["stamp", KEY]).drop_duplicates([ID, "day"]).copy()
    selected["primary"] = ~selected[ID].duplicated()
    return selected


def summary(x):
    rng = np.random.default_rng(42)
    counts = {}
    draws = {}
    audit = {}
    for group in ["PD", "HC"]:
        block = x[x.group == group]
        ok = block[block.status == "scored"]
        code = 2 * ((ok.A >= 0.5) == (group == "PD")).astype(int) + (
            (ok.C >= 0.5) == (group == "PD")
        ).astype(int)
        n = np.bincount(code, minlength=4)
        counts[group] = n
        draws[group] = (
            rng.multinomial(len(ok), n / len(ok), size=10000)
            if len(ok)
            else np.zeros((10000, 4))
        )
        audit[group] = dict(
            enrolled=len(block),
            retrieved=int((block.status != "unavailable").sum()),
            scored=len(ok),
            coverage=len(ok) / len(block) if len(block) else None,
            abstentions=block[block.status != "scored"].status.value_counts().to_dict(),
            paired=dict(zip(["both_wrong", "only_C", "only_A", "both_correct"], n)),
        )

    def interval(point, boot):
        return (
            [float(point), *np.quantile(boot, [0.025, 0.975]).tolist()]
            if np.isfinite(point)
            else None
        )

    results = {}
    bas = []
    for m, i in [("A", 2), ("C", 1)]:
        rates = []
        boots = []
        correct = []
        for g in ["PD", "HC"]:
            n = counts[g]
            k = n[i] + n[3]
            correct.append(int(k))
            den = n.sum()
            rates.append(k / den if den else np.nan)
            boots.append(
                (draws[g][:, i] + draws[g][:, 3]) / den
                if den
                else np.full(10000, np.nan)
            )
            audit[g][m + "_correct_all"] = [int(k), audit[g]["enrolled"]]
        ba = np.mean(rates)
        b = np.mean(boots, axis=0)
        bas.append((ba, b))
        scored = sum(n.sum() for n in counts.values())
        results[m] = dict(
            TP=correct[0],
            FN=counts["PD"].sum() - correct[0],
            TN=correct[1],
            FP=counts["HC"].sum() - correct[1],
            sensitivity=interval(rates[0], boots[0]),
            specificity=interval(rates[1], boots[1]),
            balanced_accuracy=interval(ba, b),
            accuracy=interval(
                sum(correct) / scored,
                sum(z[:, i] + z[:, 3] for z in draws.values()) / scored,
            )
            if scored
            else None,
        )
    delta = x.C - x.A
    return dict(
        groups=audit,
        models=results,
        seed=42,
        paired_BA_points=interval(
            100 * (bas[1][0] - bas[0][0]), 100 * (bas[1][1] - bas[0][1])
        ),
        scores_moved_same_decision=int(
            ((delta.abs() > 1e-12) & ((x.A >= 0.5) == (x.C >= 0.5))).sum()
        ),
        mean_score_change=float(delta.mean()) if delta.count() else None,
    )


def evaluate(source, models):
    if (source / "synthetic_fixture.json").exists() or "fixture" in str(source).lower():
        raise ValueError("Requires authorized real mPower export")
    chosen = attempts(source)
    known = pd.read_csv(OUT / "manifest.csv")
    pcm = set(known.signal) | set(
        pd.read_csv(PRIVATE / "short-voice/run/inventory.csv")["clip"]
    )
    # Additional development manifest hashes incorporate rate and shape.
    prior = pd.read_csv(PRIVATE / "multicorpus-v1/measurements.csv")
    if set(chosen[ID]) & (set(known.speaker.dropna()) | set(prior.speaker)):
        raise ValueError("Development participant key overlap requires adjudication")
    prior_hash = set(prior.decoded_hash)
    chosen.to_csv(WORK / "selected.csv", index=False)
    mapping = None
    if (source / "file_map.csv").exists():
        mp = read(source / "file_map.csv", [FILE, "path"])
        if mp[FILE].duplicated().any():
            raise ValueError("Duplicate file handle mapping")
        mapping = dict(zip(mp[FILE], mp.path))
    syn = connection(WORK / "synapse-cache") if mapping is None else None
    rows = []
    seen = {}
    for ix, r in chosen.iterrows():
        path = None
        for attempt in range(3):
            if not r[FILE]:
                break
            try:
                if mapping is None:
                    path = remote_files(syn, chosen.loc[[ix]]).get(r[FILE])
                else:
                    name = mapping.get(r[FILE])
                    path = source / name if name else None
                if path and path.is_file():
                    break
            except (OSError, RuntimeError):
                path = None
            if attempt < 2:
                time.sleep(0.25)
        result = dict(A=np.nan, C=np.nan, status="unavailable")
        if path and path.is_file():
            try:
                blob = pcm_wav(path)
                samples, rate = sf.read(BytesIO(blob), always_2d=True)
                raw = samples.astype("<f8").tobytes()
                key = sha(f"{rate},{samples.shape[1]}:".encode() + raw)
                if (
                    key in pcm
                    or sha(str((rate, samples.shape)).encode() + raw) in prior_hash
                    or seen.setdefault(key, r[ID]) != r[ID]
                ):
                    raise RuntimeError("Known audio overlap requires adjudication")
                result = dict(scores(models, blob), status="scored")
            except (
                Retake,
                av.error.FFmpegError,
                parselmouth.PraatError,
                ValueError,
            ) as exc:
                result.update(status="extractor_rejected", reason=str(exc))
        rows.append(result)
    d = chosen.reset_index(drop=True).join(
        pd.DataFrame(rows, columns=["A", "C", "status", "reason"])
    )
    d.to_csv(WORK / "predictions.csv", index=False)
    save(REPORT / "metrics.json", summary(d[d.primary]))
    repeat = d[d.groupby(ID)[ID].transform("size") >= 2]
    good = repeat[repeat.status == "scored"]
    res = dict(
        eligible_people=repeat[ID].nunique(),
        eligible_days=len(repeat),
        retrieved_days=int((repeat.status != "unavailable").sum()),
        scored_days=len(good),
        scored_people=good[ID].nunique(),
    )
    for m in models:
        rates = [
            np.mean(np.diff((s >= 0.5).astype(int)) != 0)
            for _, s in good.groupby(ID)[m]
            if len(s) >= 2
        ]
        res[m] = dict(
            comparable_people=len(rates),
            any_change=int(np.count_nonzero(rates)),
            mean_change_fraction=float(np.mean(rates)) if rates else None,
        )
    save(REPORT / "repeatability.json", res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    WORK.mkdir(exist_ok=True, parents=True)
    frozen = replay()
    if args.source:
        evaluate(args.source.expanduser(), frozen)
