"""Run the Phase 3 perturbation tests at every training cutoff, including endpoints."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd

from phase2.dataset import FEATURES, FILE, HASHES, ID, RAW, ROOT, SEED
from phase3.artifacts import digest
from phase3.patient_days import build_partition
from phase3.verify import assert_same_bits
from .data import load_registry, load_table

BENCHMARK = ROOT / "docs/phase_04_causality_benchmark.json"


def check_all():
    start = perf_counter()
    origins = load_table("train").set_index([ID, "day"])
    columns = load_registry().name.tolist()
    numbers = sorted(int(n) for cell in origins.source_record_numbers for n in cell.split())
    assert len(numbers) == len(set(numbers))
    keep = {0, *numbers}
    path = RAW / FILE
    if digest(path) != HASHES[FILE]:
        raise ValueError("UCI input checksum mismatch")
    # Physical CSV lines coincide with one-based source recording numbers; skip held-out lines.
    raw = pd.read_csv(path, skiprows=lambda i: i not in keep)
    raw.index = np.asarray(numbers)-1
    rng = np.random.default_rng(SEED)
    checked = 0
    for subject, records in raw.groupby(ID):
        original = origins.loc[subject]
        days = np.floor(records.test_time).astype(int)
        candidates = original.index[original.is_candidate_anchor_day]
        for day in original.index:
            for mask, fields in [(days.gt(day), FEATURES+["motor_UPDRS","total_UPDRS"]),
                                 (days.lt(day) & ~days.isin(candidates), ["motor_UPDRS","total_UPDRS"]),
                                 (days.lt(day), ["motor_UPDRS","total_UPDRS"])]:
                changed = records.copy()
                changed.loc[mask, fields] = rng.normal(1e6, 1e4, (mask.sum(),len(fields)))
                rebuilt, _ = build_partition(changed)
                assert_same_bits(original.loc[day, columns], rebuilt.loc[(subject,day), columns])
            checked += 1
    assert checked == len(origins)
    return {"training_days":checked, "registered_features":len(columns), "scenarios_per_day":3,
            "feature_bytes":"identical", "runtime_seconds":round(perf_counter()-start, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-reference",action="store_true")
    args = parser.parse_args()
    result = check_all()
    print(json.dumps(result))
    if args.record_reference:
        import platform
        import subprocess
        from importlib.metadata import version
        result.update(protocol_commit=subprocess.check_output(["git","rev-parse","protocol-v1"],cwd=ROOT,text=True).strip(),
                      data_sha256=HASHES[FILE], seed=SEED, python=platform.python_version(),
                      libraries={n:version(n) for n in ("pandas","numpy","matplotlib","Pillow")},
                      implementation_sha256=digest(ROOT/"phase4/causality.py"),
                      timing_scope="loading, rebuilding three raw perturbations and comparing features at all training cutoffs")
        with BENCHMARK.open("x") as f:
            f.write(json.dumps(result,indent=2)+"\n")
