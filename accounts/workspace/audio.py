"""Bound the native WAV decoder's working set before reading sample arrays."""

from io import BytesIO

import soundfile as sf

from phase9.acoustics import MAX_BYTES, MAX_SECONDS, Retake, decode

PCM = {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


def limits(settings, passage):
    max_bytes = 40 * 2**20 if passage else MAX_BYTES
    return min(max_bytes, int(settings.get("max_audio_mib", 40)) * 2**20), min(
        6_000_000, int(settings.get("max_decoded_samples", 6_000_000))
    )


def validated(blob, passage, max_bytes, max_samples):
    if not blob or len(blob) > max_bytes or blob[8:12] != b"WAVE":
        raise Retake("Choose a nonempty WAV within the upload size limit.")
    try:
        with sf.SoundFile(BytesIO(blob)) as source:
            if source.subtype not in PCM:
                raise Retake(
                    "Export the recording as an uncompressed PCM or floating-point WAV."
                )
            if source.frames * source.channels > max_samples:
                raise Retake(
                    "This WAV exceeds the decoded sample limit. Use a shorter take or a lower sample rate."
                )
    except sf.LibsndfileError as exc:
        raise Retake("This WAV header could not be decoded.") from exc
    return decode(
        blob, max_seconds=300 if passage else MAX_SECONDS, max_bytes=max_bytes
    )
