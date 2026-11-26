"""Run the locked training-only Phase 4 evaluation and verify two independent builds."""
import os
os.environ["MPLBACKEND"] = "Agg"
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

import pandas as pd

from phase2.dataset import ID, ROOT
from phase3.artifacts import digest
from phase4.baselines import TASKS, METHODS, cross_validate, folds, feature_sets, ceiling_references
from phase4.causality import BENCHMARK, check_all
from phase4.checks import verify
from phase4.data import load_table, load_registry
from phase4.metrics import summaries, best_baseline, paired_mae
from phase4.outputs import Outputs, OUT, DIAGNOSTIC, report, git


def generate(folder):
    out = Outputs(folder)
    frozen = git("rev-parse","protocol-v1:docs/evaluation_protocol.md")
    if frozen != git("hash-object","docs/evaluation_protocol.md"):
        raise ValueError("Protocol differs from protocol-v1; use a versioned amendment")
    table = load_table("train")
    register = feature_sets(load_registry())
    assignment = folds(table[ID])
    oof,logs = cross_validate(table,assignment)
    diagnostics = ceiling_references(table,assignment)
    scores,patient = summaries(oof)
    diag_scores,diag_patients = summaries(diagnostics)
    checks = verify(table,assignment,oof,logs,diagnostics,scores)
    live = check_all()
    benchmark = json.loads(BENCHMARK.read_text())
    for key in ("training_days","registered_features","scenarios_per_day","feature_bytes"):
        assert live[key] == benchmark[key]
    assert benchmark["implementation_sha256"] == digest(ROOT/"phase4/causality.py")
    checks["exhaustive_causality"] = {k:v for k,v in live.items() if k != "runtime_seconds"}
    checks["recorded_causality_seconds"] = benchmark["runtime_seconds"]
    checks["determinism"] = "Published only after every output matches a second full build byte for byte."
    out.json(OUT+"verification.json",checks)
    out.json(OUT+"feature_sets.json",register)
    for name,frame in [("folds",assignment),("oof_predictions",oof),("runs",logs),("baselines",scores),
                       ("patient_errors",patient),("ceiling_oof",diagnostics),("ceiling_references",diag_scores),
                       ("ceiling_patient_errors",diag_patients)]:
        if name.startswith("ceiling"):
            frame = frame.assign(reference_status=DIAGNOSTIC)
        out.csv(OUT+name+".csv",frame)
    comparisons = []
    for task in TASKS:
        best = best_baseline(scores,task)
        for cohort,rows in [("all",oof),("exact28",oof[oof.exact28])]:
            p = rows[rows.task.eq(task)]
            for model in METHODS[task]:
                values = paired_mae(p[p.model.eq(model)],p[p.model.eq(best)])
                comparisons.append((task,cohort,model,best,*values))
    out.csv(OUT+"paired_baseline_differences.csv",pd.DataFrame(comparisons,columns=[
        "task","subset","model","full_cohort_comparator","mae_minus_comparator","ci_low","ci_high"]))
    report(out,benchmark)
    out.finalize()
    print(f"All {live['training_days']} cutoffs passed in {live['runtime_seconds']:.3f} seconds.",flush=True)


def inventory(folder):
    return {p.relative_to(folder):digest(p) for p in folder.rglob("*") if p.is_file()}


def main():
    with TemporaryDirectory() as a, TemporaryDirectory() as b:
        first,second = Path(a),Path(b)
        generate(first)
        generate(second)
        files = inventory(first)
        if files != inventory(second):
            raise RuntimeError("Nondeterministic output; staged results were not published")
        for name,checksum in files.items():
            path = ROOT/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                tmp.write((first/name).read_bytes())
            Path(tmp.name).replace(path)
            assert digest(path) == checksum
        print(f"{len(files)} byte-identical artifacts. {ROOT / OUT / 'report.md'}")


if __name__ == "__main__":
    main()
