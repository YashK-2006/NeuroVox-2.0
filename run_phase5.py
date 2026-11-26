"""Build Phase 5 from frozen training inputs and publish verified artifacts."""
import os
for variable in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"
os.environ["MPLBACKEND"]="Agg"

from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

from phase2.dataset import ROOT
from phase3.artifacts import digest
from phase5.fit import fit_all
from phase5.results import check_registration, evaluate, outputs


def publish(result):
    with TemporaryDirectory() as directory:
        staged=Path(directory)
        evaluate(outputs(staged),result)
        for source in sorted(staged.rglob("*")):
            if source.is_file():
                relative=source.relative_to(staged)
                if relative.parts[:2] not in {("reports","phase_05"),("models","phase_05")}:
                    raise ValueError(f"Output outside Phase 5: {relative}")
                dest=ROOT/relative
                dest.parent.mkdir(parents=True,exist_ok=True)
                with NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
                    tmp.write(source.read_bytes())
                Path(tmp.name).replace(dest)
                assert digest(source)==digest(dest)


if __name__=="__main__":
    check_registration()
    publish(fit_all())
    print(ROOT/"reports/phase_05/report.md")
