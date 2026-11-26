"""Patient-cluster bootstrap on pooled out-of-fold predictions with tie-aware ranks."""
import numpy as np
import pandas as pd
from phase2.dataset import ID, SEED
from .baselines import METHODS

N_BOOT = 2000
METRICS = ["mae","rmse","r2","spearman","patient_macro_mae"]


def cluster_draws(n, repetitions=N_BOOT):
    sampled = np.random.default_rng(SEED).integers(n, size=(repetitions,n))
    return np.stack([np.bincount(row,minlength=n) for row in sampled])


def ratio(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def weighted_ranks(weights, inverse, order, starts):
    # Midrank minus 0.5. The common shift cancels in a correlation.
    masses = np.add.reduceat(weights[:,order],starts,axis=1)
    mid = np.cumsum(masses,axis=1)-masses/2
    return mid[:,inverse]


def rank_index(values):
    _, inverse, counts = np.unique(values,return_inverse=True,return_counts=True)
    return inverse, np.argsort(inverse,kind="stable"), np.r_[0, counts.cumsum()[:-1]]


def distribution(rows, draws):
    y, pred = rows.observed.to_numpy(),rows.predicted.to_numpy()
    _, ind = np.unique(rows[ID],return_inverse=True)
    n = np.bincount(ind)
    abs_by_id = np.bincount(ind,weights=np.abs(y-pred))
    sq_by_id = np.bincount(ind,weights=(y-pred)**2)
    # Centering first avoids cancellation in patient-resampled total sums of squares.
    centered = y - y.mean()
    sy = np.bincount(ind,weights=centered)
    sy2 = np.bincount(ind,weights=centered**2)
    draws = np.asarray(draws)
    size = draws @ n
    sse = draws @ sq_by_id
    variance_sum = draws @ sy2 - (draws @ sy)**2/size
    rank_y, rank_pred = rank_index(y),rank_index(pred)
    corr = []
    constant_outcome = []
    for block in np.array_split(draws,max(1,(len(draws)+63)//64)):
        w = block[:,ind]
        total = w.sum(axis=1,keepdims=True)
        a = weighted_ranks(w,*rank_y) - total/2
        b = weighted_ranks(w,*rank_pred) - total/2
        cov = (w*a*b).sum(axis=1)
        rank_variance = (w*a*a).sum(axis=1)
        constant_outcome.extend(rank_variance == 0)
        norm = np.sqrt(rank_variance*(w*b*b).sum(axis=1))
        corr.extend(ratio(cov,norm))
    variance_sum[constant_outcome] = 0.
    return np.column_stack((draws @ abs_by_id / size, np.sqrt(sse/size),
                            1-ratio(sse,variance_sum), corr, (draws @ (abs_by_id/n))/draws.sum(axis=1)))


def summaries(predictions):
    result, individual = [], []
    for (task, model), all_rows in predictions.groupby(["task","model"]):
        for subset,rows in [("all",all_rows),("exact28",all_rows[all_rows.exact28])]:
            count = rows[ID].nunique()
            values = distribution(rows,np.vstack((np.ones(count,dtype=int),cluster_draws(count))))
            stats = dict(task=task,model=model,subset=subset,patients=count,
                         origins=len(rows.drop_duplicates([ID,"day"])),predictions=len(rows))
            for name, vector in zip(METRICS, values.T):
                finite = vector[1:][np.isfinite(vector[1:])]
                bounds = np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
                stats.update({name:vector[0],name+"_lo":bounds[0],name+"_hi":bounds[1],name+"_valid_draws":len(finite)})
            result.append(stats)
            for subject, p in rows.groupby(ID):
                error = p.predicted-p.observed
                individual.append((task,model,subset,subject,p.day.nunique(),len(p),error.abs().mean(),error.mean(),np.sqrt((error**2).mean())))
    return pd.DataFrame(result), pd.DataFrame(individual, columns=[
        "task","model","subset",ID,"origins","predictions","mae","mean_signed_error","rmse"])


def best_baseline(scores,task):
    pool = scores[scores.task.eq(task) & scores.subset.eq("all")].set_index("model")
    return min(METHODS[task],key=lambda name:pool.at[name,"mae"])


def paired_mae(candidate, comparator):
    keys = [ID,"day","repeat","fold"]
    a,b = (x.set_index(keys).sort_index() for x in (candidate, comparator))
    if not a.index.is_unique or not a.index.equals(b.index) or not a.observed.equals(b.observed):
        raise ValueError("Paired comparisons require identical patient-day-repeat outcomes")
    data = pd.DataFrame({"delta":(a.predicted-a.observed).abs()-(b.predicted-b.observed).abs()})
    g = data.groupby(level=ID).delta.agg(["size","sum"])
    weights = cluster_draws(len(g))
    bootstrap = (weights @ g["sum"].to_numpy())/(weights @ g["size"].to_numpy())
    lo,hi = np.quantile(bootstrap,[.025,.975])
    return data.delta.mean(),lo,hi


def voice_decision(voice_predictions, legitimate_oof, scores, task):
    """For later use on the prespecified full cohort. Phase 4 supplies no voice predictions."""
    comparator = best_baseline(scores,task)
    base = legitimate_oof[legitimate_oof.task.eq(task) & legitimate_oof.model.eq(comparator)]
    if set(voice_predictions.model) != {"REDUCED_voice_time_static"} or set(voice_predictions.task) != {task}:
        raise ValueError("Decision requires only prespecified REDUCED voice predictions")
    diff,lo,hi = paired_mae(voice_predictions,base)
    mae = (base.predicted-base.observed).abs().mean()
    improvement = -diff/mae if mae > 0 else np.nan
    return {"baseline":comparator,"mae_difference":diff,"ci_low":lo,"ci_high":hi,
            "relative_improvement":improvement,"adds_value":bool(improvement >= .05 and hi < 0)}
