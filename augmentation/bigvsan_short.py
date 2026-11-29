"""Run the local Figshare and BigVSAN comparison from the project root."""
import hashlib
import json
import os
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase9.acoustics import decode, Retake
from shortvoice.acoustics import extract

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datsets/figshare-and-bigvsan"
PRIVATE = Path.home()/".local/share/neurovox"
OUT = PRIVATE / "bigvsan-short-v1"
REPORT = ROOT / "reports/bigvsan_short"
FIELDS = ["Pitch","Jitter","Shimmer","HNR"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def measure(blob):
    row,_ = extract(decode(blob))
    missing = [k+" "+row[k+"_reason"] for k in FIELDS if not np.isfinite(row[k])]
    return {k: float(row[k]) for k in FIELDS} | dict(start=row["start_sample"],end=row["end_sample"],reason=", ".join(missing))


def infer(model,blob):
    row=measure(blob)
    if row["reason"]:
        raise Retake(row["reason"])
    return model.predict_proba(pd.DataFrame([row])[FIELDS])[0,1]


def people():
    with ZipFile(DATA/"Demographics_age_sex.xlsx") as z:
        strings=["".join(e.itertext()).strip() for e in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows=ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        values=[[strings[int(c.findtext("{*}v"))] if c.get("t")=="s" else c.findtext("{*}v") for c in row[:4]] for row in rows]
    assert values[0]==["Sample ID","Label","Age","Sex"]
    d=pd.DataFrame(values[1:],columns=["speaker","group","age","sex"]).replace({"group":{"PwPD":"PD"}})
    old=pd.read_csv(PRIVATE/"figshare-only/v1/features_and_split.csv").rename(columns={"healthCode":"speaker"})
    joined=d.merge(old[["speaker","group","partition","sha256"]],on=["speaker","group"],validate="one_to_one")
    assert len(joined)==len(d)==len(old)
    return joined


def inspect_files():
    real=people().set_index("speaker")
    old=pd.read_csv(PRIVATE/"short-voice/run/inventory.csv").set_index("clip")
    rows=[]
    for group,folder,kind in [("HC","HC_AH","real"),("PD","PD_AH","real"),("HC","pretrained_40_1e5_BigVSAN_generated_control","generated"),("PD","pretrained_40_1e5_BigVSAN_generated_pathological","generated")]:
        paths=sorted(p for p in (DATA/folder).rglob("*.wav") if not p.name.startswith("._"))
        assert paths
        for p in paths:
            blob=p.read_bytes()
            with sf.SoundFile(BytesIO(blob)) as f:
                signal=sha(f"{f.samplerate},{f.channels}:".encode()+f.read(always_2d=True).astype("<f8").tobytes())
                fmt=dict(rate=f.samplerate,channels=f.channels,encoding=f.subtype,duration=len(f)/f.samplerate)
            raw=sha(blob)
            if kind=="real":
                who=real.loc[p.stem]
                assert who.group==group and who.sha256==raw and signal not in old.index
                part,speaker=who.partition,p.stem
            else:
                prev=old.loc[signal]
                assert prev.source_type==kind and prev.group==group and prev.file_sha256==raw and Path(prev.member).name==p.name
                part,speaker="generated",""
            rows.append(dict(signal=signal,path=str(p.relative_to(DATA)),speaker=speaker,source=kind,group=group,partition=part,**fmt))
    df=pd.DataFrame(rows)
    assert df.signal.is_unique and set(real.index)==set(df.query("source=='real'").speaker)
    assert df.query("source=='real'").speaker.is_unique
    return df


def process(path):
    try:
        return measure((DATA/path).read_bytes())
    except (Retake,parselmouth.PraatError,ValueError) as exc:
        return {"reason":str(exc)}


def prepare():
    d=inspect_files()
    d.to_csv(OUT/"manifest.csv",index=False)
    d.groupby(["source","group","rate","encoding","channels"]).duration.agg(["size","min","max"]).to_csv(REPORT/"inventory.csv")
    version=sha(b"".join(p.read_bytes() for p in [Path(__file__),ROOT/"shortvoice/acoustics.py",ROOT/"phase9/acoustics.py"])+parselmouth.PRAAT_VERSION.encode())
    with sqlite3.connect(OUT/"features.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS features(version,text_hash,result,PRIMARY KEY(version,text_hash))")
        cache={k:json.loads(v) for k,v in db.execute("SELECT text_hash,result FROM features WHERE version=?",(version,))}
        pending=d[~d.signal.isin(cache)]
        with ProcessPoolExecutor(6) as pool:
            for i,(key,row) in enumerate(zip(pending.signal,pool.map(process,pending.path,chunksize=16),strict=True)):
                cache[key]=row
                db.execute("INSERT OR REPLACE INTO features VALUES(?,?,?)",(version,key,json.dumps(row)))
                if i%200==0:
                    db.commit()
    return d.join(pd.DataFrame([cache[k] for k in d.signal]))


def train(parts,total):
    pieces=[]
    for d,mass in parts:
        x=d.copy()
        unit=(1/x.groupby("speaker").speaker.transform("size") if x.source.iloc[0]=="real" else pd.Series(1.,index=x.index))
        x["weight"]=unit/unit.groupby(x.group).transform("sum")*mass*total/2
        pieces.append(x)
    tr=pd.concat(pieces)
    assert np.isclose(tr.weight.sum(),total)
    return make_pipeline(StandardScaler(),LogisticRegression(C=1,random_state=42,max_iter=1000)).fit(
        tr[FIELDS],tr.group.eq("PD"),standardscaler__sample_weight=tr.weight,logisticregression__sample_weight=tr.weight)


def summarize(x,score):
    usable=x[score].notna()
    rows=x[usable]
    flags=rows[score]>=.5
    positives=flags[rows.group=="PD"].to_numpy()
    negatives=~flags[rows.group=="HC"].to_numpy()
    rng=np.random.default_rng(42)
    rates=[]
    for values in [positives,negatives]:
        rates.append(values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1) if len(values) else np.full(10000,np.nan))
    boot=(rates[0]+rates[1])/2
    tp,tn=int(positives.sum()),int(negatives.sum())
    se=tp/len(positives) if len(positives) else np.nan
    sp=tn/len(negatives) if len(negatives) else np.nan
    return dict(enrolled=len(x),scored=len(rows),accuracy=(tp+tn)/len(rows) if len(rows) else np.nan,
                sensitivity=se,specificity=sp,BA=(se+sp)/2,CI=np.quantile(boot,[.025,.975]).tolist(),
                TN=tn,FP=len(negatives)-tn,FN=len(positives)-tp,TP=tp,
                abstain_PD=int((~usable & x.group.eq("PD")).sum()),abstain_HC=int((~usable & x.group.eq("HC")).sum())),boot


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    d=prepare()
    d.to_csv(OUT/"measurements.csv",index=False)
    d.groupby(["source","partition","group","reason"],dropna=False).size().to_csv(REPORT/"flow.csv")
    usable=d[d.reason==""]
    real=usable.query("partition=='train'")
    gen=usable.query("source=='generated'")
    weight=real.speaker.nunique()
    held=d[d.partition.isin(["validation","test"])].copy()
    ok=held.reason==""
    fits={}
    for name,parts in [("A",[(real,1)]),("B",[(gen,1)]),("C",[(real,.75),(gen,.25)])]:
        model=train(parts,weight)
        joblib.dump(model,OUT/(name+".joblib"))
        held.loc[ok,name]=model.predict_proba(held.loc[ok,FIELDS])[:,1]
        fits[name]={s.source.iloc[0]:len(s) for s,_ in parts}
    held.loc[ok,"baseline"]=float(d.query("partition=='train'").group.eq("PD").mean()>.5)
    metrics={}
    for part,x in held.groupby("partition"):
        evaluated={m:summarize(x,m) for m in ["A","B","C","baseline"]}
        diff=evaluated["C"][1]-evaluated["A"][1]
        metrics[part]={m:v[0] for m,v in evaluated.items()}
        metrics[part]["paired_C_minus_A"]=[metrics[part]["C"]["BA"]-metrics[part]["A"]["BA"],*np.quantile(diff,[.025,.975])]
    held.to_csv(OUT/"held_out.csv",index=False)
    saved=pd.read_csv(OUT/"held_out.csv").dropna(subset=["C"]).iloc[0]
    assert np.isclose(infer(joblib.load(OUT/"C.joblib"),(DATA/saved.path).read_bytes()),saved.C,atol=1e-12,rtol=0)
    (REPORT/"evaluation.json").write_text(json.dumps(dict(fits=fits,metrics=metrics),indent=2))
    allreal=usable.query("source=='real'")
    final=train([(allreal,.75),(gen,.25)],weight)
    path=OUT/"C-all-development.joblib"
    joblib.dump(final,path)
    blob=(DATA/saved.path).read_bytes()
    assert infer(joblib.load(path),blob)==infer(final,blob)
    (REPORT/"refit.json").write_text(json.dumps(dict(real_people=allreal.speaker.nunique(),real_takes=len(allreal),generated=len(gen),sha256=sha(path.read_bytes()),completed_fits=4),indent=2))


if __name__=="__main__":
    main()
