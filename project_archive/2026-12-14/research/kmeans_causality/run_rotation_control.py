"""Exploratory SAE symmetry intervention: equivalent latent rotations.

An orthogonal latent rotation can be absorbed in the final encoder and initial
decoder linear layers, preserving reconstruction and norm/squared shrink loss.
Raw Euclidean distance is invariant; per-coordinate StandardScaler is generally
not. All rotations are fixed a priori here and never selected by test AUC.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","1");os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import time
import numpy as np
from analyze import fit_kmeans,squared_distances,auc

JOBS=["job_00","job_01","job_02","job_09","job_10","job_11"]

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8");tmp.replace(path)

def orthogonal(seed,d=11):
    q,r=np.linalg.qr(np.random.default_rng(9000+seed).normal(size=(d,d)))
    return q@np.diag(np.where(np.diag(r)<0,-1.,1.))

def study(path):
    with np.load(path,allow_pickle=False) as a:
        x={key:a[key] for key in ["train","test_old","test_new","attack"]}
    normal=np.concatenate([x["test_old"],x["test_new"]]);rows=[]
    center=fit_kmeans(x["train"],3)
    orig_n=np.sqrt(squared_distances(normal,center).min(1));orig_a=np.sqrt(squared_distances(x["attack"],center).min(1))
    base_raw=auc(orig_n,orig_a)
    c1=x["train"].mean(0,keepdims=True)
    base_raw1=auc(np.sqrt(squared_distances(normal,c1).min(1)),np.sqrt(squared_distances(x["attack"],c1).min(1)))
    for rotation in [-1,*range(20)]:
        q=np.eye(11) if rotation==-1 else orthogonal(rotation)
        assert np.allclose(q.T@q,np.eye(11),atol=1e-12)
        train=x["train"]@q;n=normal@q;attack=x["attack"]@q
        rn=np.sqrt(squared_distances(n,center@q).min(1));ra=np.sqrt(squared_distances(attack,center@q).min(1))
        relative=float(np.max(np.abs(np.r_[rn-orig_n,ra-orig_a])/(1+np.abs(np.r_[orig_n,orig_a]))))
        assert relative<1e-10 and abs(auc(rn,ra)-base_raw)<1e-5
        mean=train.mean(0);sd=train.std(0);sd=np.where(sd==0,1,sd)
        tr=(train-mean)/sd;nn=(n-mean)/sd;aa=(attack-mean)/sd
        for k in [1,3]:
            c=fit_kmeans(tr,k)
            ns=np.sqrt(squared_distances(nn,c).min(1));ats=np.sqrt(squared_distances(aa,c).min(1))
            rows.append(dict(rotation=rotation,k=k,standardized_auc=auc(ns,ats),
                             raw_K1_auc=base_raw1,raw_K3_auc=base_raw,
                             raw_K3_distance_relative_error=relative))
    return rows

def main(root,hours):
    out=root/"rotation_control_v1";out.mkdir(exist_ok=True);frozen=out/"plan_frozen.json"
    if not frozen.exists():save(frozen,dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
         status="Exploratory symmetry diagnostic added after initial main results; no rotation selected using outcomes.",jobs=JOBS,
         rotations=20,seed_rule="QR of iid normal matrices using NumPy seeds9000..9019; Haar sign correction",k=[1,3],
         hypothesis="Identical SAE reconstruction and shrink norms need not imply identical standardized CEN scores. Raw L2 and rotated raw prototypes must be invariant.",
         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    deadline=time.time()+hours*3600;done=[]
    while time.time()<deadline:
        for job in JOBS:
            if job in done or not (root/"campaign_v1"/job/"complete.json").exists():continue
            for path in sorted((root/"campaign_v1"/job/"latents").glob("client_*.npz")):
                target=out/job/(path.stem+".json")
                if not target.exists():
                    save(out/"status.json",dict(state="running",job=job,client=path.stem));save(target,study(path))
            done.append(job);save(out/"status.json",dict(state="waiting",completed_jobs=done))
            print(json.dumps(dict(event="rotation_complete",job=job)),flush=True)
        if len(done)==len(JOBS):break
        time.sleep(20)
    save(out/"status.json",dict(state="complete" if len(done)==len(JOBS) else "budget_stopped",completed_jobs=done))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--hours",type=float,default=4.5)
    a=p.parse_args();main(a.root,a.hours)
