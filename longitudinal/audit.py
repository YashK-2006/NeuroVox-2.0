"""Audit a source-mapped export. Keep linkage rows beside the private source."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/observed_motor_protocol.md"
WINDOWS = [(28, 7), (91, 21), (182, 30)]
TABLES = {
    "participants": "participant_id diagnosis treatment_start",
    "voice": "participant_id recording_id day task origin audio_path available_at_baseline",
    "exams": "participant_id exam_id day visit_role instrument version mode rater provenance components total med_state",
}
KEY = {"participants":"participant_id", "voice":"recording_id", "exams":"exam_id"}
STATES = {"untreated", "ON", "OFF"}


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def audio_ok(root, value):
    if not value or Path(value).is_absolute():
        return False
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        return False
    try:
        with sf.SoundFile(path) as stream:
            if not (len(stream) and stream.channels in (1,2) and stream.samplerate > 0):
                return False
            return all(np.isfinite(block).all() for block in stream.blocks(blocksize=65536))
    except (RuntimeError, ValueError):
        return False


def load_tables(root):
    missing, loaded, hashes = {}, {}, {}
    for name, fields in TABLES.items():
        path = root / (name+".csv")
        if not path.is_file():
            missing[path.name] = fields.split()
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        absent = sorted(set(fields.split()) - set(df))
        if absent:
            missing[path.name] = absent
            continue
        df = df[fields.split()].apply(lambda col: col.str.strip())
        if df[KEY[name]].eq("").any() or df[KEY[name]].duplicated().any() or df.participant_id.eq("").any():
            raise ValueError(f"Blank ID or duplicate primary key in {path.name}")
        loaded[name] = df
        hashes[path.name] = fingerprint(path)
    return loaded, missing, hashes


def treatment_compatible(start, baseline, followup):
    if baseline.med_state not in STATES or baseline.med_state != followup.med_state:
        return False
    if start == "never":
        return baseline.med_state == "untreated"
    try:
        initiation = float(start)
    except ValueError:
        return False
    if not np.isfinite(initiation):
        return False
    if baseline.med_state == "untreated":
        return initiation > followup.day
    return initiation <= baseline.day


def audit(root, pair_log=None):
    tables, missing, hashes = load_tables(root)
    counts = [dict(days=h, tolerance=w, linked_patients=None, linked_pairs=None,
                   comparable_patients=None, comparable_pairs=None) for h,w in WINDOWS]
    result = dict(protocol_sha256=fingerprint(PROTOCOL), input_sha256=hashes,
                  rows_read={n:len(d) for n,d in tables.items()}, missing_files_or_columns=missing,
                  horizons=counts, selected_days=None, fitted_models=0)
    if missing:
        result["status"] = "required inputs unavailable"
        return result

    people, voice, exams = (tables[n] for n in ("participants","voice","exams"))
    for df in (voice,exams):
        if not set(df.participant_id) <= set(people.participant_id):
            raise ValueError("Unmapped participant ID")
        df["day"] = pd.to_numeric(df.day,errors="coerce").replace([np.inf,-np.inf],np.nan)
    pd_ids = people.loc[people.diagnosis.eq("PD"),"participant_id"]
    voice = voice[voice.participant_id.isin(pd_ids)].copy()
    exams = exams[exams.participant_id.isin(pd_ids)].copy()
    total = pd.to_numeric(exams.total,errors="coerce")
    version_known = ~exams.version.str.lower().isin(["", "unknown", "na", "n/a", "unspecified"])
    complete = (exams.instrument.eq("MDS-UPDRS-III") & version_known &
                exams.rater.eq("clinician") & exams.provenance.eq("observed") &
                exams["mode"].eq("in_person") & exams.components.eq("33") &
                total.between(0,132) & total.mod(1).eq(0) & exams.day.notna())
    exams["complete"] = complete
    result.update(pd_roster=len(pd_ids), exam_rows=len(exams), usable_exam_rows=int(complete.sum()),
                  field_missing={f"{label}.{k}":int((d[k].isna()|d[k].eq("")).sum())
                                 for label,d in [("exams",exams),("voice",voice)] for k in TABLES[label].split()},
                  exam_types=[dict(zip(["mode","rater","provenance","components","n"],row)) for row in
                              exams.groupby(["mode","rater","provenance","components"]).size().reset_index().itertuples(index=False,name=None)])
    reasons, intervals, changes, initiation = Counter(), Counter(), Counter(), Counter()
    patient_sets = [(set(),set()) for _ in WINDOWS]
    for row in counts:
        row.update(linked_patients=0, linked_pairs=0, comparable_patients=0, comparable_pairs=0)
    for person in people[people.diagnosis.eq("PD")].itertuples():
        group = exams[exams.participant_id.eq(person.participant_id)]
        base = group[group.visit_role.eq("baseline")]
        if len(base)!=1 or not base.complete.all():
            reasons["missing, ambiguous or incomplete baseline exam"] += 1
            continue
        b = base.iloc[0]
        recordings = voice[voice.participant_id.eq(person.participant_id) & voice.task.eq("sustained_a") &
                           voice.origin.eq("real") & voice.available_at_baseline.eq("yes") &
                           voice.day.between(b.day-7,b.day)].sort_values(["day","recording_id"],ascending=[False,True])
        chosen = next((r for r in recordings.itertuples() if audio_ok(root,r.audio_path)),None)
        if chosen is None:
            reasons["no verified baseline phonation in window"] += 1
            continue
        follow = group[group.complete & group.version.eq(b.version) & group.day.gt(b.day) &
                       group.visit_role.eq("followup")]
        if follow.empty:
            reasons["no later comparable-form full exam"] += 1
        selected = {}
        for f in follow.itertuples():
            gap = float(f.day-b.day)
            intervals[gap] += 1
            changes[(b.med_state or "unknown")+" → "+(f.med_state or "unknown")] += 1
            try:
                start_day=float(person.treatment_start)
            except ValueError:
                start_day=np.nan
            if person.treatment_start=="never":
                timing="no initiation through follow-up"
            elif not np.isfinite(start_day):
                timing="initiation history unknown"
            elif b.day < start_day <= f.day:
                timing="initiated between examinations"
            elif start_day <= b.day:
                timing="initiated by baseline"
            else:
                timing="no initiation through follow-up"
            initiation[timing] += 1
            for i,(h,w) in enumerate(WINDOWS):
                if abs(gap-h)>w:
                    continue
                counts[i]["linked_pairs"] += 1
                patient_sets[i][0].add(person.participant_id)
                if treatment_compatible(person.treatment_start,b,f):
                    counts[i]["comparable_pairs"] += 1
                    patient_sets[i][1].add(person.participant_id)
                    key=(abs(gap-h),f.day,f.exam_id)
                    if h not in selected or key < selected[h][0]:
                        selected[h]=(key,dict(participant_id=person.participant_id,horizon=h,
                                              baseline_exam=b.exam_id,followup_exam=f.exam_id,
                                              baseline_day=b.day,followup_day=f.day,actual_days=gap,
                                              recording_id=chosen.recording_id,voice_day=chosen.day,
                                              baseline_total=int(float(b.total)),followup_total=int(float(f.total)),
                                              change_points=int(float(f.total))-int(float(b.total)),
                                              baseline_state=b.med_state,followup_state=f.med_state,
                                              treatment_start=person.treatment_start))
        if pair_log is not None:
            pair_log.extend(pair for _,pair in selected.values())
    for row,(linked,comparable) in zip(counts,patient_sets):
        row.update(linked_patients=len(linked),comparable_patients=len(comparable))
    result.update(interval_days=dict(sorted(intervals.items())), medication_transitions=dict(changes),
                  linkage_failures=dict(reasons), initiation_timing=dict(initiation),
                  selected_days=next((r["days"] for r in counts if r["comparable_patients"]>=50),None))
    result["status"] = "horizon supported for registration" if result["selected_days"] else "insufficient comparable participants"
    return result


def plot(result,path):
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    labels=["Actual exam intervals (days)","Linkage failures (participants)","Medication transitions (pairs)"]
    for ax,key,title in zip(axes,["interval_days","linkage_failures","medication_transitions"],labels):
        ax.set_title(title,fontsize=11)
        values=result.get(key,{})
        if values and key=="interval_days":
            ax.hist(list(values),weights=list(values.values()),bins=min(25,len(values)))
        elif values:
            ax.barh(range(len(values)),values.values())
            ax.set_yticks(range(len(values)),labels=[s.replace(" ","\n",2) for s in values],fontsize=8)
        else:
            ax.text(.5,.5,"Participant files unavailable" if result["missing_files_or_columns"] else "No observations",
                    ha="center",va="center",transform=ax.transAxes)
            ax.set_axis_off()
    fig.savefig(path,dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"datsets/watch-pd")
    parser.add_argument("--output",type=Path,default=ROOT/"reports/observed_motor")
    args=parser.parse_args()
    pairs=[]
    result=audit(args.source,pairs)
    if not result["missing_files_or_columns"]:
        private=args.source/"derived"
        private.mkdir(mode=0o700,exist_ok=True)
        columns = ["participant_id","horizon","baseline_exam","followup_exam","baseline_day","followup_day",
                   "actual_days","recording_id","voice_day","baseline_total","followup_total","change_points",
                   "baseline_state","followup_state","treatment_start"]
        pd.DataFrame(pairs,columns=columns).to_csv(private/"selected_pairs.csv",index=False)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(result["horizons"]).to_csv(args.output/"horizons.csv",index=False)
    plot(result,args.output/"feasibility.png")
    print(result["status"], "— selected horizon:",result["selected_days"])


if __name__=="__main__":
    main()
