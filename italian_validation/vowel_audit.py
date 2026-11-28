"""Training-only replay and private blinded packet for the frozen Italian VA2 study."""
import argparse
import json
import os
import secrets
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth as pm
from parselmouth.praat import call
import soundfile as sf

from phase9 import acoustics as app, vowel
from italian_validation.long_voice import DATA, FEATURES, PLAN, ROOT, RUN, WORK, measurement
from italian_validation.freeze import file_hash, locked
from shortvoice.common import digest, save

AUDIT = WORK / "blinded_va2_v1"
PACKET = "review"
FIELDS = ["review_id","full_a","segment_capture","pulse_adequacy","usable_start_s","usable_end_s","reason"]


def frozen_training():
    receipt = json.loads((ROOT/"reports/italian_long_voice/verification.json").read_text())
    reg = receipt["registration"]
    hashes = json.loads((RUN/"checksums.json").read_text())
    assert file_hash(RUN/"checksums.json")==receipt["checksums"]
    for name in ("train.csv","manifest.csv","split.csv","registration.json"):
        assert file_hash(RUN/name)==hashes[name]
    assert json.loads((RUN/"registration.json").read_text())==reg
    for name, expected in reg["extractor"].items():
        assert file_hash(ROOT/name)==expected
    assert file_hash(ROOT/"italian_validation/long_voice.py")==reg["code"]
    assert file_hash(PLAN)==reg["protocol"]
    assert file_hash(ROOT/"docs/italian_long_voice_amendment.md")==receipt["freeze"]["amendment"]
    assert reg["settings"]==list(map(list,app.SETTINGS))
    manifest=pd.read_csv(RUN/"manifest.csv").query("partition=='train' and visit_order==1 and take==2 and eligible")
    split=pd.read_csv(RUN/"split.csv").query("partition=='train'")
    train=pd.read_csv(RUN/"train.csv",keep_default_na=False)
    assert len(split)==len(manifest)==len(train)==27
    keys=["speaker","group","partition"]
    for fields,frame in [(keys,split),(keys+["visit","take","member","file_hash","visit_order"],train)]:
        assert manifest[fields].sort_values("speaker").reset_index(drop=True).equals(
            frame[fields].sort_values("speaker").reset_index(drop=True))
    assert train.speaker.is_unique
    replay=[]
    for row in train.itertuples():
        blob=(DATA/row.member).read_bytes()
        assert digest(blob)==row.file_hash
        actual=measurement(blob)
        if actual["reason"]!=row.reason:
            raise ValueError(f"Replay mismatch for frozen speaker {row.speaker}")
        if not row.reason:
            assert (actual["start_sample"],actual["end_sample"])==(float(row.start_sample),float(row.end_sample))
        replay.append((row,blob,actual))
    counts=Counter((r.group,not r.reason) for r,_,_ in replay)
    assert counts=={("HC",True):1,("HC",False):12,("PD",True):7,("PD",False):7}
    return replay


def diagnose(blob, actual):
    sample=app.decode(blob)
    # Observe the exact window passed to the real vowel predicate, including on a retake.
    with patch.object(app,"accepts_ah",wraps=vowel.accepts_ah) as spy:
        try:
            bounds=app.prepare(sample)
        except app.Retake as e:
            assert str(e)==actual["reason"]
            bounds=None
    assert spy.call_count==1, "The registered training cohort all reached segment selection"
    sound,pitch,start,end=spy.call_args.args
    sr=sample.rate
    i,j=round(start*sr),round(end*sr)
    assert bounds is None or bounds==(i,j)
    rows=[]
    first=""
    def check(name,value,unit,criterion,passed):
        nonlocal first
        rows.append(dict(rule=name,value=value,unit=unit,threshold=criterion,
                         execution="audit_only" if first else "original",
                         original_status="not_reached" if first else ("passed" if passed else "failed"),
                         audit_comparison="passed" if passed else "failed"))
        if not first and not passed:
            first=name

    channels,rate=sf.read(BytesIO(blob),always_2d=True)
    assert rate==sr
    check("WAV payload",len(blob),"bytes","1..12582912",0<len(blob)<=app.MAX_BYTES)
    check("WAV signature",blob[:4].decode()+"/"+blob[8:12].decode(),"FourCC","RIFF|RIFX|RF64 and WAVE",True)
    check("channels",channels.shape[1],"channels","1 or 2",channels.shape[1] in (1,2))
    check("rate",sr,"Hz","8000..96000",8000<=sr<=96000)
    check("WAV span",sample.duration,"s","0 < duration <= 30",0<sample.duration<=30)
    check("finite samples",int(np.isfinite(channels).all()),"boolean","1",np.isfinite(channels).all())
    peak=float(np.max(abs(channels)))
    check("sample magnitude",peak,"full scale","<=8",peak<=8)
    check("near-full-scale frames",sample.clipping,"fraction","<0.005 (any channel abs >=0.99)",sample.clipping<.005)
    rms=float(np.sqrt(np.mean(sample.mono**2)))
    check("level",20*np.log10(rms),"dBFS",">= -50",rms>=10**(-50/20))
    check("minimum duration",sample.duration,"s",">=0.70",sample.duration>=app.MIN_VOICED)
    voiced=pitch.selected_array["frequency"]>0
    edges=np.diff(np.r_[False,voiced,False].astype(int))
    run=(np.where(edges==-1)[0]-np.where(edges==1)[0]).max()*app.STEP
    check("longest continuously voiced run",run,"s",">=0.70 (1e-9 tolerance)",run>=.7-1e-9)
    t,x,harm,resolved=vowel.voiced_frames(sound,pitch)
    check("usable voiced frame count",len(t),"frames",">=12",len(t)>=12)
    gap=np.diff(t).max(initial=0)
    check("maximum voiced-frame gap",gap,"s","<=0.25",gap<=.25)
    m=vowel._model()
    logits=((x-m["mean"])/m["scale"])@m["weights"].T+m["bias"]
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    support=exp[:,list(m["classes"]).index("a")]/exp.sum(axis=1)
    f1,f2,_=np.exp(x[:,13:16]).T
    r1,r2=x[:,-2:].T
    open_region=(r1>=.25)&(r1<=.435)&(r2>=.39)&(r2<=.63)&(f1>=510)&(f2/f1<2.5)
    plausible=(f1>=480)&(r1>=.21)&(r2<=.65)&(f2/f1<=2.7)
    match=plausible&((support>=.5)|(open_region&(support>=.1)))&(harm>=.05)
    interior=(t>=t[0]+.1)&(t<=t[-1]-.1)
    sel=(t>=start)&(t<=end)&interior
    check("selected interior frames",int(sel.sum()),"frames",">0",sel.any())
    for name,value,threshold in [
        ("resolved resonances in segment",resolved[sel].mean(),.75),
        ("median /a/ support in segment",np.median(support[sel]),.58),
        ("matching frames across recording",match[interior].mean(),.8),
        ("matching frames in segment",match[sel].mean(),.8)]:
        check(name,value,"fraction",f">={threshold}",value>=threshold)
    edges=np.diff(np.r_[False,~match[interior],False].astype(int))
    streak=(np.where(edges==-1)[0]-np.where(edges==1)[0]).max(initial=0)
    check("longest consecutive nonmatching frames",int(streak),"frames","<5",streak<5)
    assert bool(first)==(bounds is None)
    segment=pm.Sound(sample.mono[i:j],sr)
    proc=call(segment,"To PointProcess (periodic, cc)",app.FLOOR,app.CEILING)
    pulses=np.array([call(proc,"Get time from index",n+1) for n in range(int(call(proc,"Get number of points")))])
    vals={r["name"]:r["value"] for r in app.measure(sample,(i,j))["rows"]}
    check("available acoustic measurements",sum(v is not None for v in vals.values()),"count",">0",any(v is not None for v in vals.values()))
    freq=segment.to_pitch_ac(time_step=app.STEP,pitch_floor=app.FLOOR,pitch_ceiling=app.CEILING).selected_array["frequency"]
    vals["Pitch"]=float(np.median(freq[freq>0])) if (freq>0).any() else None
    check("pulse count",len(pulses),"pulses",">=10",len(pulses)>=10)
    for name,unit in zip(FEATURES,["Hz","%","%","dB"]):
        check("finite "+name,vals[name],unit,"finite",pd.notna(vals[name]))
    assert bool(first)==bool(actual["reason"])
    frames=pd.DataFrame(dict(time_s=t,F1_Hz=f1,F2_Hz=f2,F1_F3=r1,F2_F3=r2,harmonic_fraction=harm,
                             support_a=support,resolved=resolved,open_region=open_region,plausible=plausible,
                             match=match,interior=interior,selected=sel))
    return sample,i,j,pitch,pulses,rows,first,frames


def plot_trace(path,sample,i,j,pitch,pulses):
    sr=sample.rate
    start,end=i/sr,j/sr
    fig,axes=plt.subplots(4,1,figsize=(10,6),layout="constrained")
    # Draw the full sample envelope, including short peaks.
    step=max(1,len(sample.mono)//2000)
    bins=np.arange(0,len(sample.mono),step)
    axes[0].fill_between(bins/sr,np.minimum.reduceat(sample.mono,bins),np.maximum.reduceat(sample.mono,bins),color="#284e65")
    freq=pitch.selected_array["frequency"]
    axes[1].scatter(pitch.xs()[freq>0],freq[freq>0],s=2,color="#284e65")
    for ax,label in zip(axes[:2],["Waveform","Pitch (Hz)"]):
        ax.axvspan(start,end,color="#f8b95b",alpha=.32)
        ax.set(xlim=(0,sample.duration),ylabel=label)
    axes[1].set_xlabel("Time in full recording (s)")
    axes[2].vlines(start+pulses,0,1,lw=.45,color="#284e65")
    axes[2].set(xlim=(start,end),yticks=[],ylabel="Pulse marks",xlabel="Selected segment · time in full recording (s)")
    mid=(i+j)//2
    half=round(.035*sr)
    idx=np.arange(mid-half,mid+half)
    axes[3].plot(idx/sr,sample.mono[idx],lw=.85,color="#284e65")
    for t in start+pulses:
        if idx[0]/sr<=t<=idx[-1]/sr:
            axes[3].axvline(t,lw=.9,color="#b55416")
    axes[3].set(xlim=(idx[0]/sr,idx[-1]/sr),ylabel="Waveform",xlabel="Central 70 ms · pulse marks in orange · full recording time (s)")
    fig.savefig(path,dpi=135)
    plt.close(fig)


def build():
    locked()
    if AUDIT.exists():
        verify()
        return
    replay=frozen_training()
    print("Replayed 27/27 with matching reasons; 8 accepted and 19 rejected.",flush=True)
    with TemporaryDirectory(dir=WORK) as tmp:
        stage=Path(tmp)/"audit"
        packet=stage/PACKET
        packet.mkdir(parents=True)
        media=packet/"media"
        media.mkdir()
        links,trace,frame_data,clips=[],[],[],[]
        for r,blob,actual in replay:
            rid=secrets.token_hex(6).upper()
            sample,i,j,pitch,pulses,rules,first,frames=diagnose(blob,actual)
            # PCM16 mono is exact for all frozen inputs. New WAV containers omit source metadata.
            assert r.subtype=="PCM_16" and r.channels==1
            for suffix,audio in [("full",sample.mono),("segment",sample.mono[i:j])]:
                path=media/f"{rid}-{suffix}.wav"
                sf.write(path,audio,sample.rate,subtype="PCM_16")
                restored,rate=sf.read(path)
                assert rate==sample.rate and np.array_equal(restored,audio)
            plot_trace(media/f"{rid}.png",sample,i,j,pitch,pulses)
            clips.append(dict(id=rid,start=i/sample.rate,end=j/sample.rate,duration=sample.duration))
            links.append(dict(review_id=rid,speaker=r.speaker,group=r.group,member=r.member,file_hash=r.file_hash,
                              accepted=not actual["reason"],original_reason=r.reason,replay_reason=actual["reason"],
                              first_failure=first,start_sample=i,end_sample=j,rate=sample.rate,duration_s=sample.duration))
            trace.extend(dict(review_id=rid,**rule) for rule in rules)
            frame_data.append(frames.assign(review_id=rid))
        pd.DataFrame(links).to_csv(stage/"crosswalk.csv",index=False)
        pd.DataFrame(trace).to_csv(stage/"rules.csv",index=False)
        pd.concat(frame_data).to_csv(stage/"vowel_frames.csv.gz",index=False)
        clips.sort(key=lambda c:c["id"])
        page=Path(__file__).with_name("vowel_review.html").read_text()
        (packet/"index.html").write_text(page.replace("/*CLIPS*/[]",json.dumps(clips)))
        pd.DataFrame([{"review_id":c["id"]} for c in clips],columns=FIELDS).to_csv(packet/"blank_review.csv",index=False)
        save(stage/"checksums.json",{str(p.relative_to(stage)):file_hash(p) for p in stage.rglob("*") if p.is_file()})
        verify(stage)
        stage.rename(AUDIT)


def verify(root=AUDIT):
    packet=root/PACKET
    for name,sha in json.loads((root/"checksums.json").read_text()).items():
        assert file_hash(root/name)==sha
    links=pd.read_csv(root/"crosswalk.csv")
    blank=pd.read_csv(packet/"blank_review.csv",keep_default_na=False)
    assert len(links)==len(blank)==27 and links.review_id.is_unique and blank.review_id.is_unique
    assert set(links.review_id)==set(blank.review_id) and blank[FIELDS[1:]].eq("").all().all()
    page=(packet/"index.html").read_text()
    clips=json.loads(page.split("const clips = ",1)[1].split(";\n",1)[0])
    assert len(clips)==27 and [c["id"] for c in clips]==list(blank.review_id)
    expected={"index.html","blank_review.csv"}
    for r in links.itertuples():
        clip=next(c for c in clips if c["id"]==r.review_id)
        assert (round(clip["start"]*r.rate),round(clip["end"]*r.rate))==(r.start_sample,r.end_sample)
        assert r.speaker not in page and r.member not in page and Path(r.member).name not in page
        for tail in ("-full.wav","-segment.wav",".png"):
            expected.add("media/"+r.review_id+tail)
    assert {str(p.relative_to(packet)) for p in packet.rglob("*") if p.is_file()}==expected


def compare(path):
    """Validate a completed human CSV, freeze the exact bytes, then unblind."""
    verify()
    blob=path.read_bytes()
    ratings=pd.read_csv(BytesIO(blob),dtype=str,keep_default_na=False,encoding="utf-8-sig")
    blank=pd.read_csv(AUDIT/PACKET/"blank_review.csv",dtype=str)
    if list(ratings)!=FIELDS or sorted(ratings.review_id)!=sorted(blank.review_id):
        raise ValueError("Expected all 27 review IDs exactly once and the original columns")
    for col,allowed in [(FIELDS[1],["Yes","No","Uncertain"]),(FIELDS[2],["Yes","No","Uncertain","No segment selected"]),
                        (FIELDS[3],["Adequate","Inadequate","Uncertain","No segment selected"])]:
        if not ratings[col].isin(allowed).all():
            raise ValueError(f"Incomplete or invalid {col}")
    durations={c["id"]:c["duration"] for c in json.loads((AUDIT/PACKET/"index.html").read_text().split("const clips = ",1)[1].split(";\n",1)[0])}
    for r in ratings.itertuples():
        if r.usable_start_s or r.usable_end_s or (r.full_a=="Yes" and r.segment_capture=="No"):
            if not 0<=float(r.usable_start_s)<float(r.usable_end_s)<=durations[r.review_id]+.001:
                raise ValueError("Invalid usable interval")
    dest=AUDIT/"locked_review.csv"
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(blob)
        dest.chmod(0o400)
    if file_hash(dest)!=digest(blob):
        raise ValueError("A different review is already locked")
    d=ratings.merge(pd.read_csv(AUDIT/"crosswalk.csv",keep_default_na=False),on="review_id",validate="one_to_one")
    results=[]
    for group,s in [("all",d),*d.groupby("group")]:
        for metric,den,num in [
            ("adequate segment rejected",~s.accepted,s.pulse_adequacy.eq("Adequate")),
            ("usable sustained /a/ segment rejected",~s.accepted,s.full_a.eq("Yes")&s.segment_capture.eq("Yes")&s.pulse_adequacy.eq("Adequate")),
            ("inadequate segment accepted",s.accepted,s.pulse_adequacy.eq("Inadequate")),
            ("usable /a/ elsewhere",s.full_a.eq("Yes"),s.segment_capture.eq("No")&s.usable_start_s.ne("")),
            *[(f+" uncertain",s.review_id.notna(),s[f].eq("Uncertain")) for f in FIELDS[1:4]]]:
            cases=s[den&num]
            results.append(dict(group=group,metric=metric,n=len(cases),denominator=int(den.sum()),
                                first_rules=dict(Counter(cases.first_failure.replace("","accepted")))))
    save(AUDIT/"review_comparison.json",dict(locked_sha256=digest(blob),counts=results))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["build","verify","compare"])
    parser.add_argument("ratings",nargs="?",type=Path)
    args=parser.parse_args()
    if args.action=="build":
        build()
    elif args.action=="verify":
        verify()
    elif args.ratings:
        compare(args.ratings)
    else:
        parser.error("compare requires a completed human CSV")
