"""Secondary frozen-encoder interventions; can run beside GPU training.

The metric scaler is fitted on the same full normal training pool for EVERY
reference-capacity comparison. Capacity changes therefore do not change scale.
No candidate is chosen using test AUC. Completed clients are independently saved.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from analyze import fit_kmeans,squared_distances,auc

HERE=Path(__file__).resolve().parent

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8");tmp.replace(path)

def ari(a,b):
    _,a=np.unique(a,return_inverse=True);_,b=np.unique(b,return_inverse=True)
    table=np.zeros((a.max()+1,b.max()+1),dtype=np.int64)
    np.add.at(table,(a,b),1)
    pairs=lambda x:np.sum(x*(x-1)/2)
    observed=pairs(table);aa=pairs(table.sum(1));bb=pairs(table.sum(0));total=len(a)*(len(a)-1)/2
    expected=aa*bb/total if total else 0.;den=.5*(aa+bb)-expected
    return float((observed-expected)/den) if den else 1.

def measure(z,centers):
    s={key:np.sqrt(squared_distances(x,centers).min(1)) for key,x in z.items()}
    normal=np.concatenate([s["test_old"],s["test_new"]]);q=np.quantile(s["calibration"],.95)
    return dict(auc=auc(normal,s["attack"]),fpr=float((normal>q).mean()),tpr=float((s["attack"]>q).mean()))

def client_study(path,plan):
    with np.load(path,allow_pickle=False) as a:
        data={key:a[key] for key in ["train","calibration","test_old","test_new","attack"]}
    capacity=[];initialization=[];mechanism=[]
    for std in plan["standardization"]:
        mean=data["train"].mean(0);sd=data["train"].std(0) if std else np.ones(11);sd=np.where(sd==0,1,sd)
        z={key:(x-mean)/sd for key,x in data.items()}
        for n in plan["reference_capacity"]:
            samples=plan["reference_sampling_seeds"] if n!="full" and n<len(z["train"]) else [112]
            size=len(z["train"]) if n=="full" else min(n,len(z["train"]))
            for seed in samples:
                idx=np.random.default_rng(seed).choice(len(z["train"]),size,replace=False)
                ref=z["train"][idx]
                for k in plan["k"]:
                    centers=fit_kmeans(ref,k)
                    capacity.append(dict(standardize=std,capacity=n,actual_rows=size,sampling_seed=seed,k=k,**measure(z,centers)))
        labels=[]
        for seed in plan["initialization_check"]["seeds"]:
            centers=fit_kmeans(z["train"],3,seed=seed)
            labels.append(squared_distances(z["train"],centers).argmin(1))
            initialization.append(dict(standardize=std,seed=seed,ari_vs_seed42=ari(labels[0],labels[-1]),**measure(z,centers)))
        c1=fit_kmeans(z["train"],1);c3=fit_kmeans(z["train"],3)
        label=squared_distances(z["train"],c3).argmin(1)
        means=np.array([z["train"][label==i].mean(0) if np.any(label==i) else c3[i] for i in range(3)])
        tss=float(squared_distances(z["train"],c1).sum())
        within=float(((z["train"]-means[label])**2).sum())
        between=float(sum((label==i).sum()*((means[i]-c1[0])**2).sum() for i in range(3)))
        assert np.isclose(tss,within+between,rtol=1e-10,atol=1e-10*max(1,tss))
        old_new=np.concatenate([z["test_old"],z["test_new"]])
        d1n=squared_distances(old_new,c1).min(1);d3n=squared_distances(old_new,c3).min(1)
        d1a=squared_distances(z["attack"],c1).min(1);d3a=squared_distances(z["attack"],c3).min(1)
        normal_reduction=float((d1n-d3n).mean());attack_reduction=float((d1a-d3a).mean())
        margin1=float(d1a.mean()-d1n.mean());margin3=float(d3a.mean()-d3n.mean())
        assert np.isclose(margin3-margin1,normal_reduction-attack_reduction,rtol=1e-8,atol=1e-6*max(1,abs(margin1),abs(margin3)))
        # Rank correction: bounded, fixed pairs illustrate which orderings change.
        rng=np.random.default_rng(20261130)
        ni=rng.integers(len(d1n),size=10000);ai=rng.integers(len(d1a),size=10000)
        u1=np.sign(d1a[ai]-d1n[ni]);u3=np.sign(d3a[ai]-d3n[ni])
        # A unimodal Gaussian can also have a large explained-distortion ratio.
        # This null comparison is a shape diagnostic, not a formal modality test.
        cov=np.cov(z["train"],rowvar=False,bias=True);ev,vec=np.linalg.eigh(cov)
        sqrt=vec@np.diag(np.sqrt(np.maximum(ev,0)))
        null=[]
        for seed in range(10):
            normal=np.random.default_rng(7100+seed).normal(size=z["train"].shape)@sqrt.T
            cn=fit_kmeans(normal,3)
            nt=float(((normal-normal.mean(0))**2).sum())
            nw=float(squared_distances(normal,cn).min(1).sum())
            null.append(1-nw/nt if nt else 0.)
        observed=1-float(squared_distances(z["train"],c3).min(1).sum())/tss if tss else 0.
        mechanism.append(dict(standardize=std,tss=tss,within=within,between=between,
                              decomposition_error=tss-within-between,kmeans_centroid_mean_max_error=float(np.abs(c3-means).max()),
                              normal_squared_distance_reduction=normal_reduction,attack_squared_distance_reduction=attack_reduction,
                              mean_squared_score_margin_change=margin3-margin1,
                              auc_K1=auc(np.sqrt(d1n),np.sqrt(d1a)),auc_K3=auc(np.sqrt(d3n),np.sqrt(d3a)),
                              sampled_pairs_improved=int((u3>u1).sum()),sampled_pairs_worsened=int((u3<u1).sum()),
                              distortion_ratio=observed,gaussian_null_ratio_mean=float(np.mean(null)),
                              gaussian_null_ratio_max=float(np.max(null)),
                              caution="Moment separation is not equivalent to AUC; Gaussian null comparison is not a formal modality test."))
    return dict(capacity=capacity,initialization=initialization,mechanism=mechanism)

def main(root,hours):
    plan=json.loads((HERE/"head_followup_plan.json").read_text(encoding="utf-8"))
    campaign=root/"campaign_v1";out=root/"head_followups_v1";out.mkdir(exist_ok=True)
    frozen=out/"plan_frozen.json"
    if not frozen.exists():save(frozen,dict(plan=plan,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    deadline=time.time()+hours*3600
    done=set()
    while time.time()<deadline:
        pending=False
        for job in plan["eligible_jobs"]:
            if job in done:continue
            folder=campaign/job
            if not (folder/"complete.json").exists():pending=True;continue
            for source in sorted((folder/"latents").glob("client_*.npz")):
                target=out/job/(source.stem+".json")
                if target.exists():continue
                save(out/"status.json",dict(state="running",job=job,client=source.stem))
                save(target,client_study(source,plan))
                print(json.dumps(dict(job=job,client=source.stem,state="complete")),flush=True)
                if time.time()>deadline:break
            if len(list((out/job).glob("client_*.json")))==10:done.add(job)
        if len(done)==len(plan["eligible_jobs"]):break
        save(out/"status.json",dict(state="waiting_for_frozen_encoders",completed_jobs=sorted(done)))
        if pending:time.sleep(20)
    save(out/"status.json",dict(state="complete" if len(done)==len(plan["eligible_jobs"]) else "budget_stopped",completed_jobs=sorted(done)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--hours",type=float,default=5.75)
    a=p.parse_args();main(a.root,a.hours)
