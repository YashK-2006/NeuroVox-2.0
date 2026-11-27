"""Offline sustained-/a/ input verification. The decision uses acoustic frames only."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("vowel_model.json")
FRAME_STEP = 0.05
FRAME_SECONDS = 0.064
TIP = "Please hold only one open “ah” (/a/, as in “father”) for 2–4 seconds, then try again."


@lru_cache(maxsize=12)
def _filters(rate):
    n = round(rate * FRAME_SECONDS)
    fft_size = 1 << (n - 1).bit_length()
    freq = np.fft.rfftfreq(fft_size, 1 / rate)
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    edges = 700 * (10 ** (np.linspace(mel(100), mel(3800), 34) / 2595) - 1)
    left, center, right = (x[:, None] for x in (edges[:-2], edges[1:-1], edges[2:]))
    filters = np.maximum(
        0,
        np.minimum((freq - left) / (center - left), (right - freq) / (right - center)),
    )
    filters /= filters.sum(axis=1, keepdims=True)
    basis = np.cos(
        np.pi / 32 * (np.arange(32) + 0.5)[:, None] * np.arange(1, 14)
    ) * np.sqrt(2 / 32)
    return np.hanning(n), fft_size, filters, basis


def voiced_frames(sound, pitch):
    """Return regularly sampled voiced frames across the entire clip, including other voiced runs."""
    times = np.arange(FRAME_SECONDS / 2, sound.duration - FRAME_SECONDS / 2, FRAME_STEP)
    rate = round(sound.sampling_frequency)
    window, nfft, filters, basis = _filters(rate)
    starts = np.rint((times - FRAME_SECONDS / 2) * rate).astype(int)
    frames = sound.values[0][starts[:, None] + np.arange(len(window))]
    f0 = pitch.selected_array["frequency"]
    idx = np.clip(np.rint((times - pitch.x1) / pitch.dx).astype(int), 0, len(f0) - 1)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    mask = (f0[idx] > 0) & (rms > max(1e-5, rms.max(initial=0) * 0.015))
    spectrum = abs(np.fft.rfft(frames[mask] * window, n=nfft, axis=1)) ** 2
    energies = spectrum @ filters.T
    relative = energies / np.maximum(energies.max(axis=1, keepdims=True), 1e-30)
    cepstra = np.log(np.maximum(relative, 1e-7)) @ basis
    # A single electronic tone lacks the multiple harmonics of a sustained voice.
    bins = np.fft.rfftfreq(nfft, 1 / rate)
    fundamental = abs(bins - f0[idx][mask, None]) <= 2 / FRAME_SECONDS
    harmonic_fraction = (spectrum * ~fundamental).sum(axis=1) / np.maximum(
        spectrum.sum(axis=1), 1e-30
    )
    formants = sound.to_formant_burg(time_step=FRAME_STEP, maximum_formant=5300)
    formant_hz = np.array(
        [[formants.get_value_at_time(i, t) for i in (1, 2, 3)] for t in times[mask]]
    ).reshape(-1, 3)
    # Leave unreliable tracks out of the phonetic fallback. Use neutral values in cepstral classification.
    valid = np.isfinite(formant_hz).all(axis=1)
    measured = np.where(valid[:, None], formant_hz, [550, 1500, 2700])
    ratios = measured[:, :2] / measured[:, 2, None]
    bw = np.array(
        [[formants.get_bandwidth_at_time(i, t) for i in (1, 2)] for t in times[mask]]
    ).reshape(-1, 2)
    # Overlapping half-power bands cannot independently support two vowel resonances.
    resolved = valid & (
        measured[:, 1] - measured[:, 0] > np.maximum(2 / 0.025, bw.sum(axis=1) / 2)
    )
    features = np.column_stack([cepstra, np.log(measured), ratios])
    return times[mask], features, harmonic_fraction, resolved


@lru_cache(maxsize=1)
def _model():
    m = json.loads(MODEL.read_text())
    return {
        k: np.asarray(m[k]) for k in ("mean", "scale", "weights", "bias", "classes")
    }


def accepts_ah(sound, pitch, start, end):
    times, x, harmonics, resolved = voiced_frames(sound, pitch)
    if len(times) < 12 or np.max(np.diff(times), initial=0) > 0.25:
        return False
    model = _model()
    logits = ((x - model["mean"]) / model["scale"]) @ model["weights"].T + model["bias"]
    likelihood = np.exp(logits - logits.max(axis=1, keepdims=True))
    support = likelihood[:, list(model["classes"]).index("a")] / likelihood.sum(axis=1)
    # A conservative open-vowel region supplements the sung exemplars for spoken /a/.
    # Ratios to F3 reduce the effect of vocal-tract length. Bounds are based on the
    # isolated [a]/[ɑ] clusters in Praat's Weenink formant table.
    f1, f2, _ = np.exp(x[:, 13:16]).T
    r1, r2 = x[:, -2:].T
    open_vowel = (
        (r1 >= 0.25)
        & (r1 <= 0.435)
        & (r2 >= 0.39)
        & (r2 <= 0.63)
        & (f1 >= 510)
        & (f2 / f1 < 2.5)
    )
    # Even a high classifier score must have a plausible open-vowel resonance pattern.
    plausible_open = (f1 >= 480) & (r1 >= 0.21) & (r2 <= 0.65) & (f2 / f1 <= 2.7)
    matches = (
        plausible_open
        & ((support >= 0.50) | (open_vowel & (support >= 0.10)))
        & (harmonics >= 0.05)
    )
    selected = (times >= start) & (times <= end)
    # Exclude the first and last 100 ms of the voiced onset/release from the sustained-vowel test.
    interior = (times >= times[0] + 0.10) & (times <= times[-1] - 0.10)
    selected &= interior
    if (
        not selected.any()
        or resolved[selected].mean() < 0.75
        or np.median(support[selected]) < 0.58
        or matches[interior].mean() < 0.80
        or matches[selected].mean() < 0.80
    ):
        return False
    edges = np.diff(np.r_[False, ~matches[interior], False].astype(int))
    return (np.where(edges == -1)[0] - np.where(edges == 1)[0]).max(initial=0) < 5
