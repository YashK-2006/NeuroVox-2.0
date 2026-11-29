"""Train DueVoci on Italian passage readings or score one passage from a saved fit."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path.home() / ".local/share/neurovox/italian"
OUT = ROOT / "reports/duevoci"
MODEL = OUT / "DueVoci-v1.json"
from screening.duevoci import FEATURES, extract, score


def young_visits(base):
    prepared = pd.read_csv(PRIVATE / "prepared/speaker_visits.csv").query("group == 'YHC'")
    folders = [path for path in (base / "15 Young Healthy Control").iterdir() if path.is_dir()]
    records = []
    for path in folders:
        folder = str(path.relative_to(base))
        key = hashlib.sha256(folder.encode()).hexdigest()[:20]
        records.append({"visit": key, "folder": unicodedata.normalize("NFC", folder).casefold()})
    young = prepared.merge(pd.DataFrame(records), on="visit", validate="one_to_one")
    if len(young) != 15 or not young.speaker.is_unique:
        raise ValueError("Young-control source folders do not match the 15-person roster")
    order = np.random.default_rng(42).permutation(sorted(young.speaker))
    mapping = dict(zip(order, ["train"]*9 + ["test"]*4 + ["validation"]*2))
    young["partition"] = young.speaker.map(mapping)
    return young[["folder", "speaker", "group", "partition", "visit_order"]]


def train(three_cohort=False):
    version = 2 if three_cohort else 1
    output = ROOT / "reports/duevoci_three_cohort" if three_cohort else OUT
    model_path = output / f"DueVoci-v{version}.json"
    roster = pd.read_csv(PRIVATE/"long_voice_v1/split.csv")
    manifest = pd.read_csv(PRIVATE/"long_voice_v1/manifest.csv").query("eligible").copy()
    norm = lambda s: unicodedata.normalize("NFC", s).casefold()
    manifest["folder"] = manifest.member.map(lambda s: norm(str(Path(s).parent)))
    visits = manifest[["folder","speaker","group","partition","visit_order"]].drop_duplicates()
    assert visits.folder.is_unique and roster.speaker.is_unique
    base = ROOT/"datsets/italian/Italian Parkinson's Voice and Speech"
    if three_cohort:
        young = young_visits(base)
        visits = pd.concat([visits, young], ignore_index=True)
        roster = pd.concat([roster, young[roster.columns]], ignore_index=True)
        assert roster.speaker.is_unique and visits.folder.is_unique
    files = []
    for path in sorted(base.rglob("*")):
        task = path.name[:2].upper()
        if path.suffix.lower()==".wav" and task in {"B1","B2"}:
            files.append(dict(path=path,task=task,folder=norm(str(path.parent.relative_to(base)))))
    rows = pd.DataFrame(files).merge(visits,on="folder",validate="many_to_one")
    if rows.duplicated(["speaker","visit_order","task"]).any():
        raise ValueError("Ambiguous recording slot")
    data = pd.concat([rows, pd.DataFrame([extract(path) for path in rows.path])],axis=1)
    if data.groupby("digest").speaker.nunique().max()>1:
        raise ValueError("Duplicate audio across speakers")
    usable = data.query("reason == ''").drop_duplicates("digest")
    fit = usable.query("partition == 'train'")
    weights = 1/fit.groupby("speaker").speaker.transform("size")
    scaler = StandardScaler().fit(fit[FEATURES],sample_weight=weights)
    clf = LogisticRegression(C=1).fit(scaler.transform(fit[FEATURES]),fit.group.eq("PD"),sample_weight=weights)
    model = dict(name="DueVoci",version=version,features=FEATURES,mean=scaler.mean_.tolist(),
                 scale=scaler.scale_.tolist(),coef=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]),
                 threshold=0,positive="PD",task="connected passage reading")
    model_path.write_text(json.dumps(model,indent=2)+"\n")
    model = json.loads(model_path.read_text())
    if not np.allclose([score(r,model) for _,r in fit.iterrows()],clf.decision_function(scaler.transform(fit[FEATURES])),rtol=0,atol=1e-10):
        raise ValueError("Reload mismatch")
    private = PRIVATE/f"duevoci-v{version}"
    private.mkdir(exist_ok=True, mode=0o700)
    roster.to_csv(private/"split.csv",index=False)
    data.to_csv(private/"audit.csv",index=False)
    primary = roster.merge(usable.query("task=='B1' and visit_order==1")[["speaker",*FEATURES]],how="left",on="speaker",validate="one_to_one")
    baseline_pd = fit.drop_duplicates("speaker").group.eq("PD").mean()>.5
    report = []
    for part in ("validation","test"):
        enrolled = primary.query("partition==@part")
        scored = enrolled.dropna(subset=FEATURES).copy()
        scored["score"] = [score(r,model) for _,r in scored.iterrows()]
        scored.to_csv(private/f"{part}.csv",index=False)
        pd_class = scored.group.eq("PD")
        pred = scored.score>=0
        tp,tn,fp,fn = map(int,[(pd_class & pred).sum(),(~pd_class & ~pred).sum(),(~pd_class & pred).sum(),(pd_class & ~pred).sum()])
        report.append(dict(partition=part,enrolled=len(enrolled),scored=len(scored),PD_enrolled=int(enrolled.group.eq("PD").sum()),HC_enrolled=int(enrolled.group.ne("PD").sum()),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=(tp+tn)/len(scored),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,baseline_accuracy=float((pd_class==baseline_pd).mean())))
    pd.DataFrame(report).to_csv(output/"evaluation.csv",index=False)
    counts = data.groupby(["partition","group"]).agg(speakers=("speaker","nunique"),takes=("task","size"),notched=("notch_hz",lambda x:(x!=0).sum()),rejected=("reason",lambda s:s.ne("").sum()))
    counts.to_csv(output/"flow.csv")
    print(counts,fit.groupby("group").speaker.agg(["size","nunique"]),report,sep="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score",type=Path,help="Score a connected-speech WAV with the saved fit")
    parser.add_argument("--three-cohort", action="store_true", help="Use v2 with young controls included")
    args=parser.parse_args()
    if args.score:
        r=extract(args.score)
        if r["reason"]:
            print("Unscored:",r["reason"])
        else:
            path = ROOT/"reports/duevoci_three_cohort/DueVoci-v2.json" if args.three_cohort else MODEL
            value=score(r,json.loads(path.read_text()))
            print(f"DueVoci research class: {'PD' if value>=0 else 'control'}; score {value:.4f}")
    else:
        train(args.three_cohort)
