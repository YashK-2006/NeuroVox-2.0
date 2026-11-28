"""Offline annotated-vowel path. No duration, amplitude or /a/ classifier gate."""

from itertools import groupby
from operator import itemgetter

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

from phase9.acoustics import CEILING, FLOOR, STEP, Retake, measure
from screening.features import FIELDS

CORE = ["Pitch", "Jitter", "Shimmer", "HNR", "NHR"]
UNITS = {"Pitch": "Hz", **{f["name"]: f["unit"] for f in FIELDS}}
LIMITS = (0.0, 0.0, 0.8 / CEILING, 1.25 / FLOOR, 1.3)
ERRORS = (pm.PraatError, Retake, ValueError)


def track(sample):
    sound = pm.Sound(sample.mono, sample.rate)
    try:
        pitch = sound.to_pitch_ac(
            time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING
        )
    except pm.PraatError:
        return np.array([]), np.array([]), (0, 0)
    times, freq = pitch.xs(), pitch.selected_array["frequency"]
    ix = np.flatnonzero(freq > 0)
    runs = [
        list(map(itemgetter(1), g))
        for _, g in groupby(enumerate(ix), lambda p: p[1] - p[0])
    ]
    if not runs:
        return times, freq, (0, 0)
    run = max(runs, key=len)
    return (
        times,
        freq,
        (
            max(0, round((times[run[0]] - STEP / 2) * sample.rate)),
            min(len(sample.mono), round((times[run[-1]] + STEP / 2) * sample.rate)),
        ),
    )


def pulses_for(sound):
    pulses = call(sound, "To PointProcess (periodic, cc)", FLOOR, CEILING)
    return pulses, np.array(
        [
            call(pulses, "Get time from index", k + 1)
            for k in range(call(pulses, "Get number of points"))
        ]
    )


def partial(sound, pulses):
    """Independent recovery when the app's combined measurement call raises."""
    result = {}
    for name, variant in zip(
        list(UNITS)[1:12],
        [
            "local",
            "local, absolute",
            "rap",
            "ppq5",
            "ddp",
            "local",
            "local_dB",
            "apq3",
            "apq5",
            "apq11",
            "dda",
        ],
        strict=True,
    ):
        jitter = name.startswith("Jitter")
        try:
            if pulses is None:
                raise ValueError("pulse extraction failed")
            value = (
                call(pulses, f"Get jitter ({variant})", *LIMITS)
                if jitter
                else call([sound, pulses], f"Get shimmer ({variant})", *LIMITS, 1.6)
            )
            value *= {"%": 100, "µs": 1e6, "dB": 1}[UNITS[name]]
            result[name] = (value, "" if np.isfinite(value) else "praat_undefined")
        except ERRORS as exc:
            result[name] = (np.nan, f"{type(exc).__name__}: {str(exc).splitlines()[0]}")
    try:
        h = sound.to_harmonicity_cc(
            time_step=STEP,
            minimum_pitch=FLOOR,
            silence_threshold=0.1,
            periods_per_window=1.0,
        ).values.ravel()
        h = h[np.isfinite(h) & (h != -200.0)]
        for name, values in (("HNR", h), ("NHR", 10 ** (-h / 10))):
            result[name] = (
                (np.mean(values), "")
                if len(values)
                else (np.nan, "no_valid_harmonicity_frames")
            )
    except ERRORS as exc:
        for name in ["HNR", "NHR"]:
            result[name] = (np.nan, f"{type(exc).__name__}: {str(exc).splitlines()[0]}")
    return result


def extract(sample, tracking=None, bounds=None):
    times, freq, full = track(sample) if tracking is None else tracking
    i, j = full if bounds is None else bounds
    hz = freq[(times >= i / sample.rate) & (times < j / sample.rate) & (freq > 0)]
    rms = np.sqrt(np.mean(sample.mono**2))
    row = {
        "file_s": sample.duration,
        "voiced_s": (full[1] - full[0]) / sample.rate,
        "start_sample": i,
        "end_sample": j,
        "used_s": (j - i) / sample.rate,
        "interval_reason": "longest_contiguous_pitch_run"
        if bounds is None
        else "centered_crop",
        "pitch_frames": len(hz),
        "pulses": 0,
        "periods_in_limits": 0,
        "admissible_pairs": 0,
        "clipping": sample.clipping,
        "rms_dbfs": 20 * np.log10(rms) if rms else -np.inf,
    }
    values = {name: (np.nan, "no_detected_voicing") for name in UNITS}
    pulse_times = np.array([])
    if j > i:
        sound = pm.Sound(sample.mono[i:j], sample.rate)
        points = None
        try:
            points, pulse_times = pulses_for(sound)
        except pm.PraatError:
            pass
        periods = np.diff(pulse_times)
        good = (periods >= LIMITS[2]) & (periods <= LIMITS[3])
        pairs = (
            good[:-1]
            & good[1:]
            & (
                np.maximum(periods[1:], periods[:-1])
                <= 1.3 * np.minimum(periods[1:], periods[:-1])
            )
        )
        row.update(
            pulses=len(pulse_times),
            periods_in_limits=int(good.sum()),
            admissible_pairs=int(pairs.sum()),
        )
        values["Pitch"] = (
            (float(np.median(hz)), "")
            if len(hz)
            else (np.nan, "no_pitch_frames_in_crop")
        )
        try:
            for f in measure(sample, (i, j))["rows"]:
                values[f["name"]] = (
                    (f["value"], "")
                    if f["value"] is not None
                    else (np.nan, "praat_undefined")
                )
        except ERRORS:
            values.update(partial(sound, points))
    else:
        row["interval_reason"] = "no_detected_voicing"
    for name, (value, reason) in values.items():
        row[name] = value
        row[name + "_reason"] = reason
        row[name + "_input_s"] = row["used_s"]
    return row, pulse_times + i / sample.rate
