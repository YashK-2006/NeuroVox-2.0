"""Frozen general-purpose WavLM with true-length inference and valid-frame pooling."""

import math
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from shortvoice.common import (
    CHECKPOINT,
    PRIVATE,
    PUBLIC,
    REV,
    WEIGHTS,
    digest,
    save,
    setup,
)
from shortvoice.extraction import sample_for


def checkpoint():
    CHECKPOINT.mkdir(exist_ok=True, parents=True)
    files = {
        "config.json": "cfed33769f4e9ba561b6dee7e37f86e8d7cbef28543515b18d950ceb0f5637f9",
        "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
        "pytorch_model.bin": WEIGHTS,
    }
    for name, expected in files.items():
        path = CHECKPOINT / name
        if not path.exists():
            with (
                urlopen(
                    f"https://huggingface.co/microsoft/wavlm-base/resolve/{REV}/{name}"
                ) as src,
                path.with_suffix(".part").open("wb") as dst,
            ):
                copyfileobj(src, dst)
            if digest(path.with_suffix(".part").read_bytes()) != expected:
                raise ValueError("Checkpoint download checksum failed")
            path.with_suffix(".part").replace(path)
        if digest(path.read_bytes()) != expected:
            raise ValueError("Checkpoint file mismatch: " + name)


def run():
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    setup()
    checkpoint()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model, info = WavLMModel.from_pretrained(CHECKPOINT, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Encoder weights missing or incompatible: {info}")
    model.eval().requires_grad_(False)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(CHECKPOINT)

    def encode(clips):
        batch = processor(
            clips,
            sampling_rate=16000,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        out = []
        with torch.inference_mode():
            for padded, mask in zip(
                batch.input_values, batch.attention_mask, strict=True
            ):
                x = padded[mask.bool()]
                n = int(model._get_feat_extract_output_lengths(len(x)))
                if n < 1:
                    out.append((np.full(model.config.hidden_size, np.nan), 0))
                    continue
                frames = model(x[None, :]).last_hidden_state[0]
                assert len(frames) == n
                out.append((frames.mean(0).numpy(), n))
        return out

    d = pd.read_csv(PRIVATE / "features.csv")
    clips = []
    meta = []
    for r in d.itertuples():
        s = sample_for(r.clip)
        i, j = r.start_sample, r.end_sample
        fallback = j <= i
        if fallback:
            i, j = 0, len(s.mono)
        g = math.gcd(s.rate, 16000)
        x = resample_poly(s.mono[i:j], 16000 // g, s.rate // g).astype("float32")
        clips.append(x)
        meta.append(
            {
                "clip": r.clip,
                "encoder_start": i,
                "encoder_end": j,
                "encoder_s": (j - i) / s.rate,
                "fallback": fallback,
                "resampled_samples": len(x),
            }
        )
    a = next(
        k
        for k, r in enumerate(d.itertuples())
        if r.partition == "train" and len(clips[k]) >= 400
    )
    b = next(
        k
        for k, r in enumerate(d.itertuples())
        if r.partition == "train" and len(clips[k]) != len(clips[a])
    )
    short, long = sorted([clips[a], clips[b]], key=len)
    one = encode([short])[0][0]
    two = encode([short, long])[0][0]
    assert np.array_equal(one, two)
    embedded = []
    for i in range(0, len(clips), 16):
        for k, (vec, n) in enumerate(encode(clips[i : i + 16]), i):
            embedded.append(vec)
            meta[k].update(
                valid_encoder_frames=n,
                encoder_reason="ok"
                if n and np.isfinite(vec).all()
                else "insufficient_encoder_frames",
            )
    np.save(PRIVATE / "embeddings.npy", np.stack(embedded))
    pd.DataFrame(meta).to_csv(PRIVATE / "encoder_intervals.csv", index=False)
    save(
        PUBLIC / "encoder.json",
        {
            "identifier": "microsoft/wavlm-base",
            "revision": REV,
            "weights_sha256": WEIGHTS,
            "normalization": processor.do_normalize,
            "sampling_rate": processor.sampling_rate,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "batch_alone_max_abs_difference": float(np.abs(one - two).max()),
            "tested_padding_samples": len(long) - len(short),
            "dimensions": len(one),
            "ignored_checkpoint_keys": info["unexpected_keys"],
            "frame_range": [
                min(x["valid_encoder_frames"] for x in meta),
                max(x["valid_encoder_frames"] for x in meta),
            ],
        },
    )


if __name__ == "__main__":
    run()
