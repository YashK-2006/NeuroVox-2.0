"""Read the normal-pitch pressure channel from Saarbrücken Kay NSP files for vowel tests."""

import struct
from io import BytesIO

import numpy as np
import soundfile as sf

from phase9.acoustics import decode


def read_nsp(path):
    data = path.read_bytes()
    if data[:8] != b"FORMDS16":
        raise ValueError(f"Invalid Kay header in {path}")
    pos, chunks = 12, {}
    while pos + 8 <= len(data):
        size = struct.unpack_from("<I", data, pos + 4)[0]
        chunks[data[pos : pos + 4]] = data[pos + 8 : pos + 8 + size]
        pos += 8 + size + size % 2
    rate, frames = struct.unpack_from("<II", chunks[b"HEDR"], 20)
    pcm = np.frombuffer(chunks[b"SDA_"], dtype="<i2")
    if len(pcm) != frames or rate != 50000:
        raise ValueError(f"Inconsistent NSP header in {path}")
    buf = BytesIO()
    sf.write(buf, pcm, rate, format="WAV", subtype="PCM_16")
    return decode(buf.getvalue())
