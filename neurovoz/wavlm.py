"""Branch B (comparison only): Frozen WavLM-base 768-dim valid-frame mean embeddings."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from neurovoz.constants import CACHE_DIR, CORPUS_DIR, SEED, WAVLM_CHECKPOINT
from phase9.acoustics import MAX_BYTES, decode


def extract_wavlm_partition(
    dev_features: pd.DataFrame,
    *,
    corpus_dir: Path = CORPUS_DIR,
    checkpoint_dir: Path = WAVLM_CHECKPOINT,
    out_path: Path | None = None,
    task_families: tuple[str, ...] = ("vowel_a", "ddk"),
) -> pd.DataFrame:
    """Compute frozen WavLM-base embeddings for selected development task families."""
    import torch
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Missing local WavLM checkpoint at {checkpoint_dir}")

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model, info = WavLMModel.from_pretrained(checkpoint_dir, output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"WavLM weights mismatch: {info}")
    model.eval().requires_grad_(False)
    processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint_dir)

    sub = dev_features[
        dev_features["extract_ok"] & dev_features["task_family"].isin(task_families)
    ].copy()

    rows: list[dict[str, Any]] = []
    clips: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []
    for rec in sub.itertuples():
        blob = (corpus_dir / rec.rel_path).read_bytes()
        sample = decode(blob, max_seconds=120, max_bytes=max(MAX_BYTES, len(blob) + 1))
        i, j = int(rec.start_sample), int(rec.end_sample)
        seg = sample.mono[i:j] if j > i else sample.mono
        g = gcd(sample.rate, 16000)
        x = resample_poly(seg, 16000 // g, sample.rate // g).astype("float32")
        if len(x) > 15 * 16000:
            x = x[: 15 * 16000]
        clips.append(x)
        meta.append(
            {
                "rel_path": rec.rel_path,
                "speaker_id": rec.speaker_id,
                "class_label": rec.class_label,
                "y": int(rec.y),
                "task": rec.task,
                "task_family": rec.task_family,
                "partition": rec.partition,
            }
        )

    with torch.inference_mode():
        for idx in range(0, len(clips), 16):
            batch_clips = clips[idx : idx + 16]
            batch = processor(
                batch_clips,
                sampling_rate=16000,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            for k, (padded, mask) in enumerate(
                zip(batch.input_values, batch.attention_mask, strict=True)
            ):
                x_t = padded[mask.bool()]
                n = int(model._get_feat_extract_output_lengths(len(x_t)))
                if n < 1:
                    emb = np.full(model.config.hidden_size, np.nan, dtype=np.float32)
                else:
                    frames = model(x_t[None, :]).last_hidden_state[0]
                    emb = frames.mean(dim=0).numpy().astype(np.float32)
                row = dict(meta[idx + k])
                for d_i, val in enumerate(emb):
                    row[f"wavlm_{d_i}"] = float(val)
                rows.append(row)

    df = pd.DataFrame(rows)
    dest = out_path or (CACHE_DIR / "dev_wavlm.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    return df


if __name__ == "__main__":
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    out = extract_wavlm_partition(
        dev_df,
        task_families=("vowel_a", "ddk", "listen_repeat"),
    )
    print("Extracted WavLM dev embeddings:", out.shape)
