"""Shared connected-reading feature extraction and frozen DueVoci v2 inference."""
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
import parselmouth
from scipy import signal
import soundfile as sf
from phase9.acoustics import Retake


FEATURES = ["pause_fraction", "pauses_per_second", "voiced_fraction", "pitch_iqr_st",
            "pitch_step_median_st", "intensity_iqr_db"]
RATE = 16000


def clean(audio):
    x = audio - np.mean(audio)
    blocks = x[:len(x) // 8000 * 8000].reshape(-1, 8000)
    power = np.mean(blocks**2, axis=1)
    valid = power > 1e-12
    if valid.sum() < 5:
        return x, 0
    quiet = blocks[valid & (power <= np.quantile(power[valid], .2))]
    spectrum = abs(np.fft.rfft(quiet * np.hanning(8000), axis=1))**2
    for hz in (50, 60):
        k = hz // 2
        line = spectrum[:, k]
        nearby = np.median(spectrum[:, [k-4, k-3, k+3, k+4]], axis=1)
        if (np.mean(line > 10**1.2 * nearby) >= .8 and
                np.median(line / np.maximum(spectrum.sum(axis=1), 1e-20)) >= .05):
            b, a = signal.iirnotch(hz, 25, fs=RATE)
            return signal.filtfilt(b, a, x), hz
    return x, 0


def extract(path):
    raw, rate = sf.read(path, always_2d=True)
    audit = {"rate": rate, "seconds": len(raw)/rate, "notch_hz": 0,
             "digest": hashlib.sha256(f"{rate}:{raw.shape}".encode() + raw.astype("<f8").tobytes()).hexdigest()}
    if (rate < 8000 or len(raw) < 5*rate or not np.isfinite(raw).all()
            or np.mean(np.max(abs(raw), axis=1) >= .99) >= .01):
        return dict(audit, reason="duration, rate, clipping or invalid signal")
    return dict(audit, **passage_features(raw.mean(axis=1), rate))


def passage_features(mono, rate):
    g = gcd(rate, RATE)
    x, notch_hz = clean(signal.resample_poly(mono, RATE//g, rate//g))
    audit = {"notch_hz": notch_hz}
    pitch = parselmouth.Sound(x, RATE).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=600)
    f = pitch.selected_array["frequency"]
    starts = np.clip(np.rint(pitch.xs()*RATE).astype(int)-160, 0, len(x)-320)
    sums = np.r_[0., np.cumsum(x*x)]
    db = 10*np.log10(np.maximum((sums[starts+320]-sums[starts])/320, 1e-12))
    active = (db > max(np.percentile(db,10)+8, np.percentile(db,90)-35)) | (f>0)
    idx = np.flatnonzero(active)
    if len(idx)<1 or idx[-1]-idx[0]+1 < 500 or (f>0).sum()<100:
        return dict(audit, reason="insufficient connected voiced material")
    a = slice(idx[0],idx[-1]+1)
    f, db, active = f[a], db[a], active[a]
    voiced = f>0
    pair = voiced[1:] & voiced[:-1]
    if pair.sum()<50:
        return dict(audit, reason="insufficient contiguous pitch")
    edges = np.diff(np.r_[False, ~active, False].astype(int))
    lengths = np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
    pauses = lengths[lengths>=20]
    def iqr(v):
        return np.subtract(*np.percentile(v,[75,25]))
    values = [pauses.sum()/len(f), 100*len(pauses)/len(f), voiced.mean(),
              iqr(12*np.log2(f[voiced])), np.median(abs(12*np.log2(f[1:][pair]/f[:-1][pair]))), iqr(db[active])]
    return dict(audit, reason="", **dict(zip(FEATURES, values)))


def score(row, model):
    inputs = np.array([row[k] for k in model["features"]])
    z = (inputs-model["mean"])/model["scale"]
    return float(z@model["coef"]+model["intercept"])



LABELS = [
    ("Pause fraction", "fraction", "Share of the active span in pauses of at least 200 ms."),
    ("Pause rate", "pauses/s", "Pauses of at least 200 ms per second of active span."),
    ("Voiced fraction", "fraction", "Share of frames with detected pitch within the active span."),
    ("Pitch spread", "semitones", "Interquartile range of voiced pitch."),
    ("Pitch step", "semitones", "Median absolute pitch change between adjacent voiced frames."),
    ("Intensity spread", "dB", "Interquartile range of active-frame sound levels."),
]
BUNDLE = Path(__file__).resolve().parents[1] / "reports/duevoci_three_cohort/DueVoci-v2.json"


def analyze_passage(sample):
    if sample.duration < 5:
        raise Retake("The recording is shorter than five seconds. Read the whole passage aloud.")
    if sample.clipping >= .01:
        raise Retake("At least 1% of frames are clipped. Lower the microphone gain and read the passage again.")
    row = passage_features(sample.mono, sample.rate)
    if row["reason"]:
        raise Retake("DueVoci could not measure this passage: " + row["reason"] + ".")
    model = json.loads(BUNDLE.read_text())
    if model["features"] != FEATURES or model["version"] != 2:
        raise ValueError("Unexpected DueVoci model schema")
    rows, terms = [], []
    for i, (key, (name, unit, definition)) in enumerate(zip(FEATURES, LABELS, strict=True)):
        value = float(row[key])
        rows.append(dict(name=name, value=value, unit=unit, definition=definition))
        terms.append(dict(name=name, unit=unit, value=value,
                          points=(value-model["mean"][i])/model["scale"][i]*model["coef"][i]))
    value = score(row, model)
    return dict(rows=rows, notch_hz=row["notch_hz"], wav_sha256=sample.wav_sha256,
                duevoci=dict(status="scored", label="PD" if value>=model["threshold"] else "HC",
                             threshold=model["threshold"], score=value, intercept=model["intercept"], terms=terms))
