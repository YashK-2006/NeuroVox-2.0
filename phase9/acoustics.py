"""In-memory WAV decoding and descriptive measurements of one sustained voiced segment."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np
import parselmouth as pm
import soundfile as sf
from parselmouth.praat import call

from phase9.vowel import TIP, accepts_ah

MAX_BYTES = 12 * 1024 * 1024
MAX_SECONDS = 30
STEP = 0.01
FLOOR, CEILING = 60.0, 600.0
MIN_VOICED = 0.7

SETTINGS = [
    (
        "WAV input",
        "Mono or stereo · 8–96 kHz · up to 30 s and 12 MiB. Stereo channels are averaged.",
    ),
    (
        "Quality checks",
        "Retake at ≥0.5% of frames near full scale (|sample| ≥0.99 on any channel), or mono RMS below −50 dBFS.",
    ),
    (
        "Accepted sound",
        "One sustained open /a/ (ah). The local vowel check runs across the recording before it can be analyzed.",
    ),
    (
        "Segment",
        "Longest continuous Praat-voiced run, at least 0.70 s. Use up to the middle 3 s, rounded to sample boundaries.",
    ),
    (
        "Pitch & pulses",
        "Autocorrelation pitch · 60–600 Hz · 10 ms frames. Periodic cross-correlation pulses on the selected segment.",
    ),
    (
        "Perturbation",
        "Period limits 0.8/600 to 1.25/60 s · maximum period factor 1.3 · maximum amplitude factor 1.6.",
    ),
    (
        "Harmonicity",
        "Praat cross-correlation · 10 ms step · 60 Hz minimum pitch · silence threshold 0.1 · 1 period per window.",
    ),
    (
        "Noise ratio",
        "NHR is the mean of 10^(−HNR_frame/10) across valid frames. Live measurements may differ from the precomputed UCI features.",
    ),
    ("Engine", f"Parselmouth {pm.__version__} · Praat {pm.PRAAT_VERSION}"),
]


class Retake(ValueError):
    pass


@dataclass
class Sample:
    mono: np.ndarray
    rate: int
    clipping: float
    wav_sha256: str

    @property
    def duration(self):
        return len(self.mono) / self.rate

    def playback(self):
        buf = BytesIO()
        sf.write(buf, self.mono, self.rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()


def decode(blob: bytes, *, max_seconds=MAX_SECONDS, max_bytes=MAX_BYTES) -> Sample:
    if not blob or len(blob) > max_bytes:
        raise Retake(f"Choose a nonempty WAV file under {max_bytes // 2**20} MiB.")
    if blob[:4] not in (b"RIFF", b"RIFX", b"RF64") or blob[8:12] != b"WAVE":
        raise Retake(
            "This file is not a WAV recording. Export your audio as PCM WAV and upload it again."
        )
    try:
        with sf.SoundFile(BytesIO(blob)) as src:
            rate = src.samplerate
            if src.channels not in (1, 2) or not 8000 <= rate <= 96000:
                raise Retake(
                    "Use mono or stereo WAV at a sample rate between 8 and 96 kHz."
                )
            if src.frames < 1 or src.frames > rate * max_seconds:
                raise Retake(f"Choose a nonempty clip no longer than {max_seconds} seconds.")
            audio = src.read(dtype="float64", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise Retake(
            "This WAV could not be decoded. Export a fresh PCM WAV and try again."
        ) from exc
    if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) > 8:
        raise Retake(
            "This WAV contains invalid sample values. Export it as PCM WAV and try again."
        )
    return Sample(
        audio.mean(axis=1),
        rate,
        float((np.abs(audio).max(axis=1) >= 0.99).mean()),
        sha256(blob).hexdigest(),
    )


def prepare(sample: Sample):
    """Check quality and vowel identity before exposing a sample for analysis."""
    if sample.clipping >= 0.005:
        raise Retake(
            f"{sample.clipping:.1%} of frames reach near full scale. Move farther from the microphone or lower the input gain."
        )
    rms = np.sqrt(np.mean(sample.mono**2))
    if rms < 10 ** (-50 / 20):
        raise Retake(
            "Signal level is too low. Check the microphone input, move closer and sustain a comfortable “ah”."
        )
    if sample.duration < MIN_VOICED:
        raise Retake(
            "The clip is too short for a stable voiced segment. Hold one steady “ah” for 2–4 seconds."
        )
    sound = pm.Sound(sample.mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    voiced = pitch.selected_array["frequency"] > 0
    edges = np.diff(np.r_[False, voiced, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if not len(starts) or (ends - starts).max() * STEP < MIN_VOICED - 1e-9:
        raise Retake(
            "Too little continuous voiced sound. Hold one steady “ah” for 2–4 seconds without pauses or whispering."
        )
    best = int(np.argmax(ends - starts))
    start = max(0.0, pitch.xs()[starts[best]] - STEP / 2)
    end = min(sample.duration, pitch.xs()[ends[best] - 1] + STEP / 2)
    center, half = (start + end) / 2, min(3.0, end - start) / 2
    i, j = round((center - half) * sample.rate), round((center + half) * sample.rate)
    if not accepts_ah(sound, pitch, i / sample.rate, j / sample.rate):
        raise Retake("We couldn’t verify a single sustained /a/. " + TIP)
    return i, j


def analyze(sample: Sample):
    return measure(sample, prepare(sample))


def measure(sample: Sample, bounds: tuple[int, int]):
    """Measure a previously accepted sample at its verified sample boundaries."""
    i, j = bounds
    segment = pm.Sound(sample.mono[i:j], sampling_frequency=sample.rate)
    pulses = call(segment, "To PointProcess (periodic, cc)", FLOOR, CEILING)
    limits = (0.0, 0.0, 0.8 / CEILING, 1.25 / FLOOR, 1.3)
    rows = []

    def add(name, unit, value):
        rows.append(
            {
                "name": name,
                "unit": unit,
                "value": float(value) if np.isfinite(value) else None,
            }
        )

    for label, variant, unit, factor in [
        ("Jitter", "local", "%", 100),
        ("Jitter (absolute)", "local, absolute", "µs", 1e6),
        ("Jitter (RAP)", "rap", "%", 100),
        ("Jitter (PPQ5)", "ppq5", "%", 100),
        ("Jitter (DDP)", "ddp", "%", 100),
    ]:
        add(label, unit, factor * call(pulses, f"Get jitter ({variant})", *limits))
    for label, variant, unit, factor in [
        ("Shimmer", "local", "%", 100),
        ("Shimmer (dB)", "local_dB", "dB", 1),
        ("Shimmer (APQ3)", "apq3", "%", 100),
        ("Shimmer (APQ5)", "apq5", "%", 100),
        ("Shimmer (APQ11)", "apq11", "%", 100),
        ("Shimmer (DDA)", "dda", "%", 100),
    ]:
        add(
            label,
            unit,
            factor * call([segment, pulses], f"Get shimmer ({variant})", *limits, 1.6),
        )
    harmonics = segment.to_harmonicity_cc(
        time_step=STEP,
        minimum_pitch=FLOOR,
        silence_threshold=0.1,
        periods_per_window=1.0,
    ).values.ravel()
    valid = harmonics[np.isfinite(harmonics) & (harmonics != -200.0)]
    add("HNR", "dB", np.mean(valid) if len(valid) else np.nan)
    add("NHR", "ratio", np.mean(10 ** (-valid / 10)) if len(valid) else np.nan)
    if all(row["value"] is None for row in rows):
        raise Retake(
            "Praat could not measure this segment. Record a steadier “ah” in a quieter room."
        )
    return {
        "start": i / sample.rate,
        "end": j / sample.rate,
        "start_sample": i,
        "end_sample": j,
        "sample_rate": sample.rate,
        "rows": rows,
        "wav_sha256": sample.wav_sha256,
        "parselmouth_version": pm.__version__,
        "praat_version": pm.PRAAT_VERSION,
        "extraction_spec": "phase-09+sustained-a-1",
        "pitch_floor": FLOOR,
        "pitch_ceiling": CEILING,
    }
