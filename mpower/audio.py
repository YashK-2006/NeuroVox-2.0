"""Decode the phonation payload while preserving decoded PCM, then use the app entry point."""

from hashlib import sha256
from io import BytesIO

import av
import numpy as np
import soundfile as sf
from parselmouth import PraatError

from phase9.acoustics import MAX_BYTES, MAX_SECONDS, Retake, decode
from screening.features import INPUTS, extract


def pcm_wav(source):
    raw = source.read_bytes()
    if raw[:4] in (b"RIFF", b"RF64", b"RIFX") and raw[8:12] == b"WAVE":
        return raw
    frames = []
    with av.open(BytesIO(raw)) as container:
        streams = container.streams.audio
        if len(streams) != 1:
            raise Retake("Invalid audio stream count")
        length, spec = 0, None
        for frame in container.decode(streams[0]):
            rate, channels = frame.sample_rate, len(frame.layout.channels)
            if (
                channels not in (1, 2)
                or not 8000 <= rate <= 96000
                or spec not in (None, (rate, channels))
            ):
                raise Retake("Unsupported or changing audio format")
            spec = rate, channels
            arr = frame.to_ndarray()
            arr = arr.T if frame.format.is_planar else arr.reshape(-1, channels)
            if arr.dtype.kind == "u":
                arr = (arr.astype(float) - 128) / 128
            elif arr.dtype.kind == "i":
                arr = arr.astype(float) / (2 ** (8 * arr.dtype.itemsize - 1))
            else:
                arr = arr.astype(float)
            length += len(arr)
            if length > rate * MAX_SECONDS or length * channels * 8 + 128 > MAX_BYTES:
                raise Retake("Converted WAV exceeds app duration or size limits")
            frames.append(arr)
    if not frames:
        raise Retake("No decoded audio frames")
    pcm = np.concatenate(frames)
    out = BytesIO()
    sf.write(out, pcm, spec[0], format="WAV", subtype="DOUBLE")
    out.seek(0)
    check, rate = sf.read(out, dtype="float64", always_2d=True)
    if rate != spec[0] or not np.array_equal(pcm, check, equal_nan=True):
        raise RuntimeError("Decoded audio changed during WAV conversion")
    return out.getvalue()


def reason(exc):
    if isinstance(exc, av.error.FFmpegError):
        return "undecodable_audio"
    msg = str(exc).lower()
    for key, name in [
        ("full scale", "clipping"),
        ("too low", "low_level"),
        ("continuous voiced", "insufficient_voicing"),
        ("too short", "too_short"),
        ("single sustained", "unverified_vowel"),
        ("unavailable required", "unavailable_feature"),
    ]:
        if key in msg:
            return name
    return "unmeasurable_or_invalid_audio"


def measure(path):
    if path is None or not path.is_file():
        return {"reason": "missing_file"}
    if path.stat().st_size > MAX_BYTES:
        return {"reason": "oversized_file"}
    details = {}
    try:
        wav = pcm_wav(path)
        sample = decode(wav)
        digest = sha256(
            sample.rate.to_bytes(4, "little") + sample.mono.astype("<f8").tobytes()
        ).hexdigest()
        details["pcm_hash"] = digest
        result, values = extract(wav)
        return {
            "reason": "",
            "pcm_hash": digest,
            "start_sample": result["start_sample"],
            "end_sample": result["end_sample"],
            **dict(zip(INPUTS, values.tolist(), strict=True)),
        }
    except (Retake, av.error.FFmpegError, PraatError) as e:
        return {**details, "reason": reason(e)}
