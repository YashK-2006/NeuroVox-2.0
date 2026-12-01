"""Phase 1: Reproducible speaker-locked test split and repeated StratifiedGroupKFold."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

from neurovoz.constants import (
    CACHE_DIR,
    OUTER_REPEATS,
    OUTER_SPLITS,
    RESULTS_DIR,
    SEED,
    TEST_FRACTION,
)


def _age_band(age: float) -> str:
    if pd.isna(age):
        return "unknown"
    return "ge68" if float(age) >= 68.0 else "lt68"


def _build_strata(speakers: pd.DataFrame) -> pd.Series:
    """Construct class+sex+age_band strata, merging any singleton cell cleanly."""
    raw = (
        speakers["class_label"].astype(str)
        + "_"
        + speakers["sex_label"].astype(str)
        + "_"
        + speakers["age"].map(_age_band)
    )
    counts = raw.value_counts()
    fallback = speakers["class_label"].astype(str) + "_" + speakers["sex_label"].astype(str)
    merged = np.where(raw.map(counts) >= 2, raw, fallback)
    merged_s = pd.Series(merged, index=speakers.index)
    m_counts = merged_s.value_counts()
    return pd.Series(
        np.where(merged_s.map(m_counts) >= 2, merged_s, speakers["class_label"].astype(str)),
        index=speakers.index,
    )


def create_splits(manifest: pd.DataFrame, *, seed: int = SEED) -> dict[str, object]:
    """Create locked 20% speaker test split and 5x3 repeated StratifiedGroupKFold dev folds."""
    verified = manifest[manifest["verified_cohort"]].copy()
    speakers = (
        verified[["speaker_id", "class_label", "y", "sex_label", "age"]]
        .drop_duplicates("speaker_id")
        .sort_values("speaker_id")
        .reset_index(drop=True)
    )
    if len(speakers) != 108:
        raise ValueError(f"Expected 108 verified speakers, got {len(speakers)}")

    strata = _build_strata(speakers)
    _dev_idx, test_idx = train_test_split(
        np.arange(len(speakers)),
        test_size=TEST_FRACTION,
        random_state=seed,
        stratify=strata,
    )
    speakers["partition"] = "development"
    speakers.loc[test_idx, "partition"] = "test"

    dev_spk = speakers[speakers["partition"] == "development"].sort_values("speaker_id").reset_index(drop=True)
    test_spk = speakers[speakers["partition"] == "test"].sort_values("speaker_id").reset_index(drop=True)

    assert not (set(dev_spk["speaker_id"]) & set(test_spk["speaker_id"]))

    # Verify StratifiedGroupKFold at recording level (all recordings of a speaker stay together)
    dev_rec = verified[verified["speaker_id"].isin(dev_spk["speaker_id"])].sort_values(
        ["speaker_id", "task"]
    ).reset_index(drop=True)

    repeats_out: dict[str, dict[str, int]] = {}
    for rep in range(OUTER_REPEATS):
        sgkf = StratifiedGroupKFold(
            n_splits=OUTER_SPLITS, shuffle=True, random_state=seed + rep
        )
        spk_fold: dict[str, int] = {}
        for fold, (_, val_rec_idx) in enumerate(
            sgkf.split(dev_rec[["speaker_id"]], dev_rec["y"], groups=dev_rec["speaker_id"])
        ):
            val_speakers = set(dev_rec.iloc[val_rec_idx]["speaker_id"].unique())
            for sid in val_speakers:
                if sid in spk_fold:
                    raise AssertionError(f"Speaker {sid} assigned to multiple folds in repeat {rep}")
                spk_fold[sid] = int(fold)
        if set(spk_fold) != set(dev_spk["speaker_id"]):
            raise AssertionError("Fold assignment did not cover all development speakers")
        repeats_out[f"repeat_{rep}"] = {sid: spk_fold[sid] for sid in sorted(spk_fold)}

    speakers["age_clean"] = speakers["age"].where(speakers["age"].notna(), None)
    speaker_records = [
        {
            "speaker_id": str(r.speaker_id),
            "class_label": str(r.class_label),
            "y": int(r.y),
            "sex_label": str(r.sex_label),
            "age": None if pd.isna(r.age) else float(r.age),
            "partition": str(r.partition),
        }
        for r in speakers.itertuples()
    ]
    payload = {
        "seed": seed,
        "test_fraction": TEST_FRACTION,
        "outer_splits": OUTER_SPLITS,
        "outer_repeats": OUTER_REPEATS,
        "n_verified_speakers": len(speakers),
        "n_development_speakers": len(dev_spk),
        "n_test_speakers": len(test_spk),
        "development_class_counts": dev_spk["class_label"].value_counts().to_dict(),
        "test_class_counts": test_spk["class_label"].value_counts().to_dict(),
        "development_sex_counts": dev_spk["sex_label"].value_counts().to_dict(),
        "test_sex_counts": test_spk["sex_label"].value_counts().to_dict(),
        "speakers": speaker_records,
        "dev_repeats": repeats_out,
    }
    return payload


def inner_cv_folds(dev_train_df: pd.DataFrame, *, n_splits: int = 5, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return speaker-grouped stratified inner folds on a development subset."""
    groups = dev_train_df["speaker_id"].to_numpy()
    y = dev_train_df["y"].to_numpy()
    n_spk = dev_train_df["speaker_id"].nunique()
    k = min(n_splits, int(dev_train_df.groupby("speaker_id")["y"].first().value_counts().min()), n_spk)
    if k < 2:
        raise ValueError("Too few speakers per class for inner grouped CV")
    # StratifiedGroupKFold on recording rows guarantees all takes of a speaker stay together
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(dev_train_df)), y, groups=groups))


def speaker_stratified_folds(speakers_df: pd.DataFrame, *, n_splits: int = 5, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Speaker-level stratified CV splits for speaker-aggregated tables."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(speakers_df)), speakers_df["y"].to_numpy()))


def save_split_manifest(payload: dict[str, object], out_path: Path | None = None) -> Path:
    dest = out_path or (RESULTS_DIR / "split_manifest.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    dest.write_text(text)
    sha_path = dest.with_suffix(".sha256")
    sha_path.write_text(hashlib.sha256(text.encode()).hexdigest() + "  " + dest.name + "\n")
    return dest


def load_split_manifest(path: Path | None = None) -> dict[str, object]:
    src = path or (RESULTS_DIR / "split_manifest.json")
    return json.loads(src.read_text())


def main() -> None:
    manifest = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    payload = create_splits(manifest, seed=SEED)
    dest = save_split_manifest(payload)
    print(f"Saved split manifest to {dest}")
    print("Dev classes:", payload["development_class_counts"], "Test classes:", payload["test_class_counts"])
    print("Dev sex:", payload["development_sex_counts"], "Test sex:", payload["test_sex_counts"])


if __name__ == "__main__":
    main()
