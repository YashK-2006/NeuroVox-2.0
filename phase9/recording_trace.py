"""Display accepted and review-only vowel windows in full-recording coordinates."""

import numpy as np
import parselmouth as pm
from parselmouth.praat import call

from phase9.acoustics import CEILING, FLOOR, STEP, Sample


def recording_trace(sample: Sample, bounds: tuple[int, int] | None) -> dict:
    rate = sample.rate
    pitch = pm.Sound(sample.mono, rate).to_pitch_ac(
        time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING
    )
    if bounds is None:
        # The frozen prepare() returns no bounds on vowel-identity failure.
        # Reconstruct its candidate from the same voiced frames for display only.
        voiced = pitch.selected_array["frequency"] > 0
        edges = np.diff(np.r_[False, voiced, False].astype(int))
        starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
        longest = int(np.argmax(ends - starts))
        start = max(0, pitch.xs()[starts[longest]] - STEP / 2)
        end = min(sample.duration, pitch.xs()[ends[longest] - 1] + STEP / 2)
        mid, half = (start + end) / 2, min(3, end - start) / 2
        first, last = round((mid - half) * rate), round((mid + half) * rate)
    else:
        first, last = bounds
    segment = pm.Sound(sample.mono[first:last], rate)
    points = call(segment, "To PointProcess (periodic, cc)", FLOOR, CEILING)
    pulses = []
    if call(points, "Get number of points"):
        pulses = (call(points, "To Matrix").values[0] + first / rate).tolist()
    mid = (first + last) // 2
    half = round(0.035 * rate)
    return {
        "candidate": bounds is None,
        "first": first,
        "last": last,
        "pitch_start": pitch.x1,
        "pitch_step": pitch.dx,
        "pitch_hz": pitch.selected_array["frequency"].tolist(),
        "pulse_times": pulses,
        "detail_first": mid - half,
        "detail_samples": sample.mono[mid - half : mid + half].tolist(),
    }
