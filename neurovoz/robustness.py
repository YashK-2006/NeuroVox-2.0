"""Phase 5: Degradation robustness, 16 kHz sensitivity, and Italian cross-corpus transfer."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from math import gcd
from typing import Any, cast

import av
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth as pm
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from neurovoz.constants import (
    BOOTSTRAP_DRAWS,
    CACHE_DIR,
    CORPUS_DIR,
    FIGURES_DIR,
    HOTDESK_DIR,
    ITALIAN_DIR,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
)
from neurovoz.features import (
    VOWEL_BRANCH_A_FEATURES,
    extract_from_sample,
    extract_from_wav_bytes,
)
from neurovoz.metrics import select_youden_threshold, speaker_bootstrap_summary
from neurovoz.plotting import PALETTE, configure_style, save_figure
from neurovoz.splits import load_split_manifest
from neurovoz.train import (
    fit_calibrated_model,
    predict_with_artifact,
    speaker_balanced_weights,
)
from phase9.acoustics import Retake, Sample, decode


def _resample(mono: np.ndarray, orig_rate: int, target_rate: int) -> np.ndarray:
    if orig_rate == target_rate:
        return mono
    g = gcd(orig_rate, target_rate)
    return resample_poly(mono, target_rate // g, orig_rate // g)


def _codec_roundtrip(mono: np.ndarray, rate: int, *, codec: str, bit_rate: int, enc_rate: int) -> tuple[np.ndarray, int]:
    """Encode/decode audio in memory via PyAV without touching disk."""
    pcm = _resample(mono, rate, enc_rate)
    pcm = np.clip(pcm, -0.99, 0.99)
    fmt = "ogg" if codec == "libopus" else "mp3"
    buf = BytesIO()
    with av.open(buf, mode="w", format=fmt) as out_c:
        stream = cast(av.AudioStream, out_c.add_stream(codec, rate=enc_rate))
        stream.bit_rate = bit_rate
        stream.layout = "mono"
        arr = np.rint(pcm * 32767.0).astype(np.int16)[None, :]
        frame = av.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        frame.sample_rate = enc_rate
        for packet in stream.encode(frame):
            out_c.mux(packet)
        for packet in stream.encode(None):
            out_c.mux(packet)
    buf.seek(0)
    chunks = []
    with av.open(buf, mode="r", format=fmt) as in_c:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=enc_rate)
        for frame in in_c.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().ravel())
    decoded = np.concatenate(chunks).astype(np.float64) if chunks else np.zeros_like(pcm)
    return decoded, enc_rate


def degrade_audio_in_memory(
    wav_bytes: bytes,
    condition: str,
    *,
    seed: int = SEED,
) -> tuple[Sample, bool]:
    """Apply realistic channel/app degradation in memory and return decoded Sample."""
    sample = decode(wav_bytes, max_seconds=30)
    mono = sample.mono.copy()
    rate = sample.rate
    rng = np.random.default_rng(seed)

    if condition == "clean":
        pass
    elif condition == "resample_16k":
        mono = _resample(mono, rate, 16000)
        rate = 16000
    elif condition.startswith("noise_snr_"):
        snr_db = float(condition.removeprefix("noise_snr_").removesuffix("db"))
        rms = max(float(np.sqrt(np.mean(mono**2))), 1e-8)
        noise_std = rms / (10.0 ** (snr_db / 20.0))
        mono = mono + rng.normal(0.0, noise_std, size=len(mono))
    elif condition == "codec_opus_24k":
        mono, rate = _codec_roundtrip(mono, rate, codec="libopus", bit_rate=24000, enc_rate=48000)
    elif condition == "codec_mp3_64k":
        mono, rate = _codec_roundtrip(mono, rate, codec="libmp3lame", bit_rate=64000, enc_rate=44100)
    elif condition == "gain_-12db":
        mono = mono * (10.0 ** (-12.0 / 20.0))
    elif condition == "gain_+6db":
        mono = np.clip(mono * (10.0 ** (6.0 / 20.0)), -1.0, 1.0)
    elif condition == "short_silences":
        gap = np.zeros(round(0.15 * rate), dtype=np.float64)
        mid = len(mono) // 2
        mono = np.concatenate([gap, mono[:mid], gap, mono[mid:], gap])
    else:
        raise ValueError(f"Unknown degradation condition: {condition}")

    out_buf = BytesIO()
    sf.write(out_buf, np.clip(mono, -1.0, 1.0), rate, format="WAV", subtype="PCM_16")
    out_sample = decode(out_buf.getvalue(), max_seconds=30)
    return out_sample, True


def _extract_degraded_item(
    job: tuple[int, str, str, int, int, bytes, str],
) -> dict[str, Any] | None:
    idx, rel_path, speaker_id, y_val, fold, wav_bytes, cond = job
    try:
        sample, _ = degrade_audio_in_memory(wav_bytes, cond, seed=SEED + idx)
        feats = extract_from_sample(sample, task_family="vowel_a", enforce_ah_gate=True)
        return {
            "rel_path": rel_path,
            "speaker_id": speaker_id,
            "y": y_val,
            "fold": fold,
            "feats": feats,
        }
    except (Retake, pm.PraatError, ValueError):
        return None


def run_degradation_tests(
    dev_df: pd.DataFrame,
    split_manifest: dict[str, Any],
    *,
    model_name: str,
) -> pd.DataFrame:
    """Train clean model per outer fold (repeat_0) and evaluate degraded val audio."""
    va_clean = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")].copy()
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    fold_map: dict[str, int] = split_manifest["dev_repeats"]["repeat_0"]

    # Fit 5 clean outer-fold artifacts once
    fold_artifacts: dict[int, dict[str, Any]] = {}
    folds = va_clean["speaker_id"].map(fold_map).to_numpy()
    for fold in range(split_manifest["outer_splits"]):
        tr_df = va_clean[folds != fold].reset_index(drop=True)
        art, _, _ = fit_calibrated_model(
            tr_df, feat_cols, model_name, inner_seed=SEED + 200 + fold
        )
        fold_artifacts[fold] = art

    conditions = (
        "clean",
        "resample_16k",
        "noise_snr_20db",
        "noise_snr_10db",
        "noise_snr_5db",
        "codec_opus_24k",
        "codec_mp3_64k",
        "gain_-12db",
        "gain_+6db",
        "short_silences",
    )

    rows = []
    raw_cache = {
        r.rel_path: (CORPUS_DIR / r.rel_path).read_bytes()
        for r in va_clean.itertuples()
    }
    workers = min(8, os.cpu_count() or 4)
    clean_thresh = 0.5

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for cond in conditions:
            jobs = [
                (
                    idx,
                    rec.rel_path,
                    rec.speaker_id,
                    int(rec.y),
                    fold_map[rec.speaker_id],
                    raw_cache[rec.rel_path],
                    cond,
                )
                for idx, rec in enumerate(va_clean.itertuples())
            ]
            results = list(pool.map(_extract_degraded_item, jobs, chunksize=8))
            oof_rows = []
            app_gate_ok = 0
            extract_ok = 0
            for item in results:
                if item is None:
                    continue
                extract_ok += 1
                feats = item["feats"]
                if feats["app_gate_passed"]:
                    app_gate_ok += 1
                feat_df = pd.DataFrame([{c: feats[c] for c in feat_cols}])
                prob = float(predict_with_artifact(fold_artifacts[item["fold"]], feat_df)[0])
                oof_rows.append(
                    {
                        "speaker_id": item["speaker_id"],
                        "y": item["y"],
                        "prob": prob,
                    }
                )

            if not oof_rows:
                rows.append(
                    {
                        "condition": cond,
                        "recordings_total": len(va_clean),
                        "recordings_extracted": 0,
                        "coverage_pct": 0.0,
                        "app_gate_pct": 0.0,
                        "speakers_scored": 0,
                        "auroc": float("nan"),
                        "auroc_lo": float("nan"),
                        "auroc_hi": float("nan"),
                        "balanced_accuracy": float("nan"),
                        "bacc_lo": float("nan"),
                        "bacc_hi": float("nan"),
                        "sensitivity": float("nan"),
                        "specificity": float("nan"),
                        "brier": float("nan"),
                    }
                )
                continue
            rec_df = pd.DataFrame(oof_rows)
            spk_df = rec_df.groupby(["speaker_id", "y"], as_index=False)["prob"].mean()
            if cond == "clean":
                clean_thresh = select_youden_threshold(
                    spk_df["y"].to_numpy(), spk_df["prob"].to_numpy()
                )
            sm = speaker_bootstrap_summary(
                spk_df,
                prob_col="prob",
                threshold=clean_thresh,
                draws=BOOTSTRAP_DRAWS,
                seed=SEED,
            )
            rows.append(
                {
                    "condition": cond,
                    "recordings_total": len(va_clean),
                    "recordings_extracted": extract_ok,
                    "coverage_pct": 100.0 * extract_ok / len(va_clean),
                    "app_gate_pct": 100.0 * app_gate_ok / len(va_clean),
                    "speakers_scored": len(spk_df),
                    "auroc": sm["auroc"]["value"],
                    "auroc_lo": sm["auroc"]["ci_low"],
                    "auroc_hi": sm["auroc"]["ci_high"],
                    "balanced_accuracy": sm["balanced_accuracy"]["value"],
                    "bacc_lo": sm["balanced_accuracy"]["ci_low"],
                    "bacc_hi": sm["balanced_accuracy"]["ci_high"],
                    "sensitivity": sm["sensitivity"]["value"],
                    "specificity": sm["specificity"]["value"],
                    "brier": sm["brier"]["value"],
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "robustness_degradation.csv", index=False)
    return out


def _load_italian_va(target_rate: int = 16000) -> pd.DataFrame:
    """Load sustained /a/ (VA1/VA2) from local Italian Parkinson's Voice & Speech corpus."""
    rows = []
    cohort_map = {
        "22 Elderly Healthy Control": ("HC_elderly", 0),
        "28 People with Parkinson's disease": ("PD", 1),
        "15 Young Healthy Control": ("HC_young", 0),
    }
    for folder_name, (cohort_label, y_val) in cohort_map.items():
        base = ITALIAN_DIR / folder_name
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.wav")):
            if not p.name.upper().startswith("VA"):
                continue
            # Speaker identity inside cohort: normalized person folder name + code letters
            m = re.match(r"VA([12])(.+?)(\d{2}[MF])", p.name, re.IGNORECASE)
            spk_token = (
                f"{cohort_label}_{p.parent.name.strip().lower()}_{m.group(3).upper()}"
                if m
                else f"{cohort_label}_{p.parent.name.strip().lower()}"
            )
            try:
                feats = extract_from_wav_bytes(
                    p.read_bytes(),
                    task_family="vowel_a",
                    enforce_ah_gate=False,
                    target_rate=target_rate,
                )
                rows.append(
                    {
                        "corpus": "italian",
                        "cohort": cohort_label,
                        "speaker_id": spk_token,
                        "y": y_val,
                        "rel_path": p.relative_to(ITALIAN_DIR).as_posix(),
                        **feats,
                    }
                )
            except (Retake, pm.PraatError, ValueError):
                continue
    return pd.DataFrame(rows)


def _extract_16k_neurovoz_va(dev_df: pd.DataFrame) -> pd.DataFrame:
    """Extract 16 kHz harmonized Branch A features for NeuroVoz development /a/."""
    va_clean = dev_df[dev_df["extract_ok"] & (dev_df["task_family"] == "vowel_a")].copy()
    rows = []
    for rec in va_clean.itertuples():
        try:
            feats = extract_from_wav_bytes(
                (CORPUS_DIR / rec.rel_path).read_bytes(),
                task_family="vowel_a",
                enforce_ah_gate=False,
                target_rate=16000,
            )
            rows.append(
                {
                    "corpus": "neurovoz",
                    "speaker_id": rec.speaker_id,
                    "y": int(rec.y),
                    "rel_path": rec.rel_path,
                    **feats,
                }
            )
        except (Retake, pm.PraatError, ValueError):
            continue
    return pd.DataFrame(rows)


def _cross_corpus_transfer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    direction: str,
    model_name: str,
    per_corpus_z: bool = False,
) -> dict[str, Any]:
    """Train on train_df (5-fold inner Platt calibration) and evaluate on test_df."""
    feat_cols = list(VOWEL_BRANCH_A_FEATURES)
    if not per_corpus_z:
        art, _, _ = fit_calibrated_model(train_df, feat_cols, model_name, inner_seed=SEED + 300)
        probs = predict_with_artifact(art, test_df)
        train_probs = predict_with_artifact(art, train_df)
    else:
        # Explicitly labelled NON-DEPLOYABLE sensitivity analysis (uses test cohort mean/SD)
        imp = SimpleImputer(strategy="median")
        x_tr = imp.fit_transform(train_df[feat_cols])
        x_te = imp.transform(test_df[feat_cols])
        sc_tr = StandardScaler().fit(x_tr)
        sc_te = StandardScaler().fit(x_te)
        clf = LogisticRegression(C=0.1, max_iter=3000, random_state=SEED)
        clf.fit(sc_tr.transform(x_tr), train_df["y"].to_numpy(), sample_weight=speaker_balanced_weights(train_df))
        probs = clf.predict_proba(sc_te.transform(x_te))[:, 1]
        train_probs = clf.predict_proba(sc_tr.transform(x_tr))[:, 1]

    tr_spk = train_df.assign(prob=train_probs).groupby(["speaker_id", "y"], as_index=False)["prob"].mean()
    thresh = 0.5 if per_corpus_z else select_youden_threshold(tr_spk["y"].to_numpy(), tr_spk["prob"].to_numpy())
    te_spk = test_df.assign(prob=probs).groupby(["speaker_id", "y"], as_index=False)["prob"].mean()
    sm = speaker_bootstrap_summary(
        te_spk, prob_col="prob", threshold=thresh, draws=BOOTSTRAP_DRAWS, seed=SEED
    )
    return {
        "direction": direction,
        "per_corpus_standardization": per_corpus_z,
        "train_speakers": int(train_df["speaker_id"].nunique()),
        "test_speakers": int(te_spk["speaker_id"].nunique()),
        "threshold_used": float(thresh),
        "auroc": sm["auroc"]["value"],
        "auroc_lo": sm["auroc"]["ci_low"],
        "auroc_hi": sm["auroc"]["ci_high"],
        "balanced_accuracy": sm["balanced_accuracy"]["value"],
        "bacc_lo": sm["balanced_accuracy"]["ci_low"],
        "bacc_hi": sm["balanced_accuracy"]["ci_high"],
        "sensitivity": sm["sensitivity"]["value"],
        "specificity": sm["specificity"]["value"],
        "brier": sm["brier"]["value"],
    }


def _channel_shift_check(nv_16k: pd.DataFrame, it_16k: pd.DataFrame) -> pd.DataFrame:
    """Compare NeuroVoz HC vs Italian Elderly HC vs Hotdesk public /a/ vowels."""
    hd_rows = []
    if HOTDESK_DIR.exists():
        for p in sorted(HOTDESK_DIR.glob("*.wav")):
            try:
                feats = extract_from_wav_bytes(
                    p.read_bytes(), task_family="vowel_a", enforce_ah_gate=False, target_rate=16000
                )
                hd_rows.append({"source": "Hotdesk_public", "speaker_id": p.stem, **feats})
            except (Retake, pm.PraatError, ValueError):
                continue
    nv_hc = nv_16k[nv_16k["y"] == 0].assign(source="NeuroVoz_HC")
    it_hc = it_16k[it_16k["cohort"] == "HC_elderly"].assign(source="Italian_Elderly_HC")
    combined = pd.concat([nv_hc, it_hc, pd.DataFrame(hd_rows)], ignore_index=True)

    check_cols = [
        "jitter_local_pct",
        "shimmer_local_pct",
        "hnr_db",
        "cpps_db",
        "f0_mean_hz",
        "spectral_centroid_mean_hz",
        "mfcc_1_mean",
    ]
    rows = []
    for src, grp in combined.groupby("source"):
        spk = grp.groupby("speaker_id", as_index=False)[check_cols].mean()
        for col in check_cols:
            s = spk[col].dropna()
            rows.append(
                {
                    "source": src,
                    "n_speakers": len(spk),
                    "feature": col,
                    "mean": float(s.mean()),
                    "std": float(s.std()) if len(s) > 1 else 0.0,
                    "median": float(s.median()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES_DIR / "robustness_channel_shift.csv", index=False)
    return out


def _make_robustness_figures(
    deg_df: pd.DataFrame,
    cc_df: pd.DataFrame,
    ch_df: pd.DataFrame,
) -> None:
    # Figure 15: Degradation curve
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    yp = np.arange(len(deg_df))
    axes[0].errorbar(
        deg_df["auroc"],
        yp,
        xerr=[deg_df["auroc"] - deg_df["auroc_lo"], deg_df["auroc_hi"] - deg_df["auroc"]],
        fmt="o",
        color=PALETTE["HC"],
        capsize=3,
        label="Speaker AUROC",
    )
    axes[0].errorbar(
        deg_df["balanced_accuracy"],
        yp + 0.18,
        xerr=[
            deg_df["balanced_accuracy"] - deg_df["bacc_lo"],
            deg_df["bacc_hi"] - deg_df["balanced_accuracy"],
        ],
        fmt="s",
        color=PALETTE["PD"],
        capsize=3,
        label="Balanced Accuracy",
    )
    axes[0].axvline(0.5, color="#718096", linestyle=":")
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(deg_df["condition"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.3, 1.0)
    axes[0].set_xlabel("Score (95% CI)")
    axes[0].set_title("A. /a/ Performance Under Signal Degradation")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.5)

    axes[1].barh(yp - 0.15, deg_df["coverage_pct"], height=0.3, color=PALETTE["accent"], label="Extraction coverage %")
    axes[1].barh(yp + 0.15, deg_df["app_gate_pct"], height=0.3, color=PALETTE["warn"], label="Strict app /a/ gate %")
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(deg_df["condition"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 108)
    axes[1].set_xlabel("Recordings passing (%)")
    axes[1].set_title("B. Extraction & App-Gate Pass Rate")
    axes[1].legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig15_degradation_robustness")

    # Figure 16: Cross-corpus transfer & channel shift
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    yp_c = np.arange(len(cc_df))
    colors_c = [PALETTE["warn"] if r.per_corpus_standardization else PALETTE["HC"] for r in cc_df.itertuples()]
    for idx, r in enumerate(cc_df.itertuples()):
        axes[0].errorbar(
            r.auroc,
            idx,
            xerr=[[r.auroc - r.auroc_lo], [r.auroc_hi - r.auroc]],
            fmt="o",
            color=colors_c[idx],
            capsize=3,
        )
    axes[0].axvline(0.5, color="#718096", linestyle=":")
    axes[0].set_yticks(yp_c)
    axes[0].set_yticklabels(
        [
            f"{r.direction}" + (" [non-deploy Z]" if r.per_corpus_standardization else "")
            for r in cc_df.itertuples()
        ],
        fontsize=7.5,
    )
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Speaker AUROC (95% CI)")
    axes[0].set_title("A. Cross-Corpus Transfer (16 kHz Harmonized)")

    shift_feats = ["jitter_local_pct", "shimmer_local_pct", "hnr_db", "cpps_db"]
    sub_ch = ch_df[ch_df["feature"].isin(shift_feats)]
    piv = sub_ch.pivot(index="feature", columns="source", values="mean").loc[shift_feats]
    # Normalize each feature to NeuroVoz_HC mean=1 for compact relative display
    rel = piv.div(piv["NeuroVoz_HC"], axis=0)
    x = np.arange(len(shift_feats))
    w = 0.25
    for idx, src in enumerate([c for c in ("NeuroVoz_HC", "Italian_Elderly_HC", "Hotdesk_public") if c in rel.columns]):
        axes[1].bar(x + (idx - 1) * w, rel[src], width=w, label=src)
    axes[1].axhline(1.0, color="#2D3748", linestyle=":", linewidth=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(shift_feats, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean relative to NeuroVoz HC (=1.0)")
    axes[1].set_title("B. Healthy-Control Channel Shift (16 kHz)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR, "fig16_cross_corpus_and_channel")


def run_robustness() -> dict[str, Any]:
    """Execute Phase 5 degradation and cross-corpus analyses on dev data only."""
    configure_style()
    dev_df = pd.read_parquet(CACHE_DIR / "development_features.parquet")
    split_manifest = load_split_manifest()
    train_summary = json.loads((RESULTS_DIR / "train_summary.json").read_text())
    if set(dev_df["partition"].unique()) != {"development"}:
        raise AssertionError("Phase 5 must use development partition only!")

    primary_model = str(train_summary["primary_best_model"])
    deg_df = run_degradation_tests(dev_df, split_manifest, model_name=primary_model)

    nv_16k = _extract_16k_neurovoz_va(dev_df)
    it_16k = _load_italian_va(target_rate=16000)
    it_elderly = it_16k[it_16k["cohort"].isin(["HC_elderly", "PD"])].copy()

    cc_rows = [
        _cross_corpus_transfer(
            nv_16k,
            it_elderly,
            direction="NeuroVoz -> Italian (Elderly HC vs PD)",
            model_name=primary_model,
            per_corpus_z=False,
        ),
        _cross_corpus_transfer(
            it_elderly,
            nv_16k,
            direction="Italian (Elderly HC vs PD) -> NeuroVoz",
            model_name=primary_model,
            per_corpus_z=False,
        ),
        _cross_corpus_transfer(
            nv_16k,
            it_elderly,
            direction="NeuroVoz -> Italian (Elderly HC vs PD)",
            model_name="logreg_l2",
            per_corpus_z=True,
        ),
        _cross_corpus_transfer(
            it_elderly,
            nv_16k,
            direction="Italian (Elderly HC vs PD) -> NeuroVoz",
            model_name="logreg_l2",
            per_corpus_z=True,
        ),
    ]
    cc_df = pd.DataFrame(cc_rows)
    cc_df.to_csv(TABLES_DIR / "robustness_cross_corpus.csv", index=False)

    ch_df = _channel_shift_check(nv_16k, it_16k)
    _make_robustness_figures(deg_df, cc_df, ch_df)

    summary = {
        "degradation": deg_df.to_dict(orient="records"),
        "cross_corpus": cc_rows,
        "browser_hc_available": False,
        "browser_hc_note": "No human browser-recorded HC WAVs exist in checkout; used public Hotdesk sustained /a/ and Italian Elderly HC for 16 kHz channel-shift reference.",
    }
    (RESULTS_DIR / "robustness_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_robustness(), indent=2))
