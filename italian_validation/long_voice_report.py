"""Build aggregate results from sealed speaker-level decisions."""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

from italian_validation.freeze import file_hash
from italian_validation.long_voice import DATA, RUN, PUBLIC, PLAN, ROOT, predict_wav, decoded, signal_id
from italian_validation.report import metrics
from shortvoice.common import save


def exact(success, n, alpha):
    if n == 0:
        return np.nan, np.nan
    return (beta.ppf(alpha/2,success,n-success+1) if success else 0.,
            beta.ppf(1-alpha/2,success+1,n-success) if success<n else 1.)


def estimates(d, field, model, partition):
    row = metrics(d,field,True)
    row.update(model=model,partition=partition)
    bounds = []
    for measure,good,bad in [("sensitivity","tp","fn"),("specificity","tn","fp")]:
        n = row[good]+row[bad]
        row[measure+"_exact_lo"],row[measure+"_exact_hi"] = exact(row[good],n,.05)
        bounds.append(exact(row[good],n,.025))
    row["ba_conservative_lo"],row["ba_conservative_hi"] = np.mean(bounds,axis=0)
    return row


def publish():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    read = lambda name: pd.read_csv(RUN/(name+".csv"))
    reg = json.loads((RUN/"registration.json").read_text())
    freeze = json.loads((RUN/"freeze.json").read_text())
    assert file_hash(PLAN)==reg["protocol"] and file_hash(ROOT/"docs/italian_long_voice_amendment.md")==freeze["amendment"]
    assert file_hash(ROOT/"italian_validation/long_voice.py") == reg["code"]
    for source,h in reg["extractor"].items():
        assert file_hash(ROOT/source)==h
    people, manifest, splits = read("roster"), read("manifest"), read("split")
    vowel_hashes = set(manifest.signal_hash)
    others = [p for p in DATA.rglob("*") if p.suffix.lower()==".wav" and not p.name.upper().startswith("VA")]
    for p in others:
        audio, rate, _ = decoded(p.read_bytes())
        assert signal_id(rate,audio.shape[1],audio) not in vowel_hashes
    inv = people.groupby("group").speaker.nunique().rename("rostered").to_frame()
    inv["eligible_speakers"] = splits.groupby("group").size()
    inv["candidate_takes"] = manifest.groupby("group").size()
    inv["eligible_takes"] = manifest[manifest.eligible].groupby("group").size()
    inv.fillna(0).astype(int).to_csv(PUBLIC/"inventory.csv")
    held = read("held_out")
    rows = pd.concat([read("train"),held],ignore_index=True)
    primary = splits.merge(rows.query("take == 2"),on=["speaker","group","partition"],how="left",validate="one_to_one")
    primary["reason"] = np.where(primary.member.isna(),"missing designated VA2",primary.reason.fillna("scored"))
    primary["scored"] = primary.reason.eq("scored")
    primary["status"] = np.where(primary.scored,"scored","insufficient recording quality")
    primary[primary.partition.ne("train")].to_csv(RUN/"primary_endpoints.csv",index=False)
    coverage = primary.groupby(["partition","group"]).scored.agg(["size","sum","mean"])
    coverage.columns=["enrolled","scored","coverage"]
    coverage.to_csv(PUBLIC/"coverage.csv")
    primary.groupby(["partition","group","reason"]).size().rename("speakers").to_csv(PUBLIC/"quality.csv")
    results = []
    for part, d in primary[primary.partition.ne("train")].groupby("partition"):
        for field,label in [("score","exploratory acoustic"),("prior","training prevalence"),("demographic","age and sex")]:
            results.append(estimates(d,field,label,part))
    ext = read("external")
    assert len(ext)==len(splits) and ext.speaker.is_unique
    for field,model in [("score","frozen short_voice"),("prior","PC-GITA prior")]:
        results.append(estimates(ext,field,model,"Italian external"))
    results = pd.DataFrame(results)
    results.to_csv(PUBLIC/"performance.csv",index=False)
    # Source demographics for a missing primary come from that person's first visit VA1.
    demo = manifest.query("eligible and visit_order == 1 and take == 1").set_index("speaker")
    for k in ["age","male"]:
        primary[k] = primary[k].fillna(primary.speaker.map(demo[k]))
    audit = primary.groupby("group").agg(enrolled=("speaker","size"),age_known=("age","count"),
        median_age=("age","median"),min_age=("age","min"),max_age=("age","max"),male=("male","sum"),
        sex_known=("male","count"),duration_known=("duration","count"),median_duration_s=("duration","median"),
        min_duration_s=("duration","min"),max_duration_s=("duration","max"),app_accepted=("scored","sum"))
    audit.to_csv(PUBLIC/"cohort_audit.csv")
    primary.groupby(["group","rate","channels"]).size().rename("recordings").to_csv(PUBLIC/"formats.csv")
    scored = primary[primary.scored]
    scored.groupby(["partition","group"])[["Jitter","Shimmer"]].describe().to_csv(PUBLIC/"perturbation.csv")
    secondary = held.pivot(index=["partition","group","speaker"],columns="take",values="score")
    pair_rows=[]
    for (part,g),sub in secondary.groupby(level=["partition","group"]):
        valid=sub.dropna()
        pair_rows.append(dict(partition=part,group=g,enrolled=len(sub),paired=len(valid),
                              agreeing=int(((valid[1]>0)==(valid[2]>0)).sum())))
    pd.DataFrame(pair_rows).to_csv(PUBLIC/"repeat_agreement.csv",index=False)
    fig,ax=plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    coverage.coverage.unstack().loc[["train","validation","test"]].plot.bar(ax=ax[0],rot=0,ylim=(0,1),ylabel="Fraction scored")
    ax[0].set_title("Primary-take coverage")
    for a,k in zip(ax[1:],["Jitter","Shimmer"]):
        for i,g in enumerate(["HC","PD"]):
            y=np.sort(scored.loc[scored.group.eq(g),k])
            a.scatter(i+np.linspace(-.08,.08,len(y)),y,s=20)
        a.set(xticks=[0,1],xticklabels=["Older HC","PD"],ylabel=k+" (%)",title="One accepted take per speaker")
    fig.savefig(PUBLIC/"coverage_and_perturbation.png",dpi=170)
    plt.close(fig)
    example=json.loads((RUN/"example.json").read_text())
    r=primary[primary.speaker.eq(example["speaker"])].iloc[0]
    assert r.partition=="test" and file_hash(DATA/r.member)==example["sha256"]
    value=predict_wav((DATA/r.member).read_bytes(),joblib.load(RUN/"pipeline.joblib"))
    np.testing.assert_allclose(value["research_score"],r.score,rtol=0,atol=1e-12)
    save(PUBLIC/"verification.json",dict(freeze=freeze,registration=reg,checksums=file_hash(RUN/"checksums.json"),
         other_task_wavs_checked=len(others),cross_task_decoded_matches=0,
         parity_absolute_difference=abs(value["research_score"]-r.score),test_batches=1))
    print(inv.fillna(0).astype(int).to_string(),coverage.to_string(),results[["partition","model","eligible","scored","balanced_accuracy"]].to_string(index=False),sep="\n")
