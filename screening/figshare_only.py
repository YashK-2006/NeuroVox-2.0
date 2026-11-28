"""Rebuild the registered real-only Figshare screening model and score a local WAV."""
import argparse
import json
import os
from hashlib import md5, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

from augmentation.run import FIG, ID, INPUTS, ROOT, dump, fit, process, split, wavs

SOURCE = ROOT / "datsets/figshare-and-bigvsan"
PRIVATE = Path.home() / ".local/share/neurovox"
OUTPUT = PRIVATE / "figshare-only/v1"


def manifest():
    workbook = SOURCE / "Demographics_age_sex.xlsx"
    controls = SOURCE / "HC_AH.zip"
    for path in [workbook, controls]:
        if md5(path.read_bytes()).hexdigest() != FIG[path.name][1]:
            raise ValueError("Figshare source checksum mismatch")
    with ZipFile(workbook) as z:
        strings = ["".join(e.itertext()) for e in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        pairs = [[strings[int(c.findtext("{*}v"))].strip() for c in row[:2]] for row in rows]
    assert pairs[0] == ["Sample ID", "Label"]
    people = pd.DataFrame(pairs[1:], columns=[ID,"group"]).replace({"group":{"PwPD":"PD"}})
    assert people[ID].is_unique and people.group.value_counts().to_dict() == {"HC":41,"PD":40}
    with ZipFile(controls) as z:
        members = [(Path(n).stem,"HC",n) for n in wavs(z)]
    members.extend((p.stem,"PD",p.name) for p in (SOURCE/"PD_AH").glob("*.wav"))
    rows = split(people).merge(pd.DataFrame(members,columns=[ID,"group","member"]),
                               on=[ID,"group"],how="outer",indicator=True,validate="one_to_one")
    assert rows._merge.eq("both").all()
    original = pd.read_csv(PRIVATE/"augmentation/results/split_manifest.csv")
    keys = [ID,"group","partition"]
    pd.testing.assert_frame_equal(rows[keys].sort_values(ID).reset_index(drop=True),
                                  original[keys].sort_values(ID).reset_index(drop=True))
    # Retain the historical within-split row order for numerical reproduction.
    return original[keys].merge(rows[[ID,"member"]],on=ID,validate="one_to_one")


def extract_rows(rows):
    records=[]
    with ZipFile(SOURCE/"HC_AH.zip") as z:
        for row in rows.to_dict("records"):
            blob=z.read(row["member"]) if row["group"]=="HC" else (SOURCE/"PD_AH"/row["member"]).read_bytes()
            records.append({**row,**process(blob)})
    return pd.DataFrame(records)


def build(dest):
    roster=manifest()
    dev=extract_rows(roster[roster.partition.ne("test")])
    train=dev.query("partition=='train' and reason=='usable'").assign(source="Figshare")
    val=dev.query("partition=='validation' and reason=='usable'")
    bundle=fit(train,train.iloc[:0],val)
    joblib.dump(bundle,dest/"screening.joblib")
    frozen=joblib.load(dest/"screening.joblib")
    test=extract_rows(roster[roster.partition.eq("test")])
    rows=pd.concat([dev,test],ignore_index=True)
    assert rows.sha256.is_unique
    historic=PRIVATE/"augmentation/results"
    # The organized PD directory replaced the original ZIP. Verify each real waveform.
    expected=pd.read_csv(historic/"clip_results.csv",usecols=[ID,"source","sha256","reason"]).query("source=='Figshare'")
    for key in ["sha256","reason"]:
        pd.testing.assert_series_equal(rows.set_index(ID)[key].sort_index(),expected.set_index(ID)[key].sort_index())
    use=test.reason.eq("usable")
    test.loc[use,"score"]=frozen["model"].decision_function(test.loc[use,INPUTS])
    test["decision"]="insufficient recording quality"
    test.loc[use,"decision"]=np.where(test.loc[use,"score"]>=frozen["threshold"],"PD","HC")
    previous=pd.read_csv(historic/"test_predictions.csv").set_index(ID).sort_index()
    current=test[use].set_index(ID).sort_index()
    assert current.index.equals(previous.index)
    np.testing.assert_allclose(current.score,previous.A_score,atol=1e-10,rtol=0)
    original=json.loads((ROOT/"reports/figshare_augmentation/evaluation.json").read_text())["models"]["A"]
    assert frozen["threshold"]==original["threshold"]
    tn,fp,fn,tp=confusion_matrix(current.group,current.decision,labels=["HC","PD"]).ravel().tolist()
    assert [tn,fp,fn,tp]==[original[k] for k in ("tn","fp","fn","tp")]
    rows.to_csv(dest/"features_and_split.csv",index=False)
    test.to_csv(dest/"test_decisions.csv",index=False)
    counts=rows.assign(scored=rows.reason.eq("usable")).groupby(["partition","group"]).scored.agg(["size","sum"])
    counts.to_csv(dest/"coverage.csv")
    dump(dest/"result.json",dict(source="Figshare 23849127 v1",threshold=frozen["threshold"],fit_by_class=train.group.value_counts().to_dict(),
         validation_scored=len(val),test_scored=len(current),test_total=len(test),tn=tn,fp=fp,fn=fn,tp=tp,
         sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
         auc=float(roc_auc_score(current.group.eq("PD"),current.score)),features=INPUTS,
         bundle_sha256=sha256((dest/"screening.joblib").read_bytes()).hexdigest(),historical_scores_reproduced=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["build","score"])
    parser.add_argument("wav",nargs="?",type=Path)
    args=parser.parse_args()
    if "PHASE8_UNLOCK" in os.environ:
        parser.error("Unset PHASE8_UNLOCK")
    os.umask(0o077)
    if args.action=="build" and not OUTPUT.exists():
        OUTPUT.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
            stage=Path(tmp)/"run"
            stage.mkdir()
            build(stage)
            stage.rename(OUTPUT)
    result=json.loads((OUTPUT/"result.json").read_text())
    path=OUTPUT/"screening.joblib"
    assert sha256(path.read_bytes()).hexdigest()==result["bundle_sha256"]
    if args.action=="build":
        print(json.dumps(result,indent=2))
        return
    if not args.wav:
        parser.error("score requires a WAV path")
    recording=process(args.wav.read_bytes())
    if recording["reason"]!="usable":
        print(json.dumps({"status":"insufficient recording quality","reason":recording["reason"]}))
        return
    bundle=joblib.load(path)
    score=float(bundle["model"].decision_function(pd.DataFrame([recording])[INPUTS])[0])
    print(json.dumps({"status":"scored","research_score":score,"research_class":"PD" if score>=bundle["threshold"] else "HC"}))


if __name__=="__main__":
    main()
