"""Post-job-00 hypothesis refinement: is K-means repairing global anisotropy?

This exploratory control was added after seeing job_00. Later split results had
not yet been inspected. The test compares K1 and K3 under the SAME covariance
whitening, with shrinkage fixed at .01/.1/1. It is not a newly independent test
dataset and is never used to select a final winning setting.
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

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8");tmp.replace(path)

def run(path):
    with np.load(path,allow_pickle=False) as a:
        data={k:a[k] for k in ["train","calibration","test_old","test_new","attack"]}
    rows=[]
    for std in [False,True]:
        mean=data["train"].mean(0);scale=data["train"].std(0) if std else np.ones(11);scale=np.where(scale==0,1,scale)
        z={k:(x-mean)/scale for k,x in data.items()}
        cov=np.cov(z["train"],rowvar=False,bias=True);v=float(np.trace(cov)/11)
        for alpha in [.01,.1,1.]:
            regularized=(1-alpha)*cov+alpha*max(v,1e-30)*np.eye(11)
            ev,vec=np.linalg.eigh(regularized);W=vec@np.diag(1/np.sqrt(np.maximum(ev,1e-30)))@vec.T
            whitened={key:x@W for key,x in z.items()}
            for k in [1,3]:
                c=fit_kmeans(whitened["train"],k)
                scores={role:np.sqrt(squared_distances(x,c).min(1)) for role,x in whitened.items()}
                normal=np.concatenate([scores["test_old"],scores["test_new"]]);attack=scores["attack"]
                q=np.quantile(scores["calibration"],.95)
                row=dict(standardize=std,covariance_shrinkage=alpha,k=k,auc=auc(normal,attack),
                         fpr=float((normal>q).mean()),tpr=float((attack>q).mean()))
                if k==1:
                    inv=np.linalg.inv(regularized)
                    brute={key:np.einsum("ni,ij,nj->n",x,inv,x) for key,x in z.items()}
                    direct=auc(np.concatenate([brute["test_old"],brute["test_new"]]),brute["attack"])
                    row["auc_vs_direct_mahalanobis_error"]=row["auc"]-direct
                    assert abs(row["auc_vs_direct_mahalanobis_error"])<1e-5
                rows.append(row)
    return rows

def main(root,hours):
    main=root/"campaign_v1";out=root/"whitening_control_v1";out.mkdir(exist_ok=True)
    frozen=out/"plan_frozen.json"
    if not frozen.exists():
        save(frozen,dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             motivation="Job00 covariance-based K1 nearly matched K3; distinguish global anisotropy from remaining multimodal/local geometry.",
             status="Post-hoc hypothesis generation from job00, prospective fixed settings for later jobs; exploratory overall.",
             k=[1,3],standardize=[False,True],covariance_shrinkage=[.01,.1,1.],
             source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    deadline=time.time()+hours*3600;done=[]
    while time.time()<deadline:
        protocol=json.loads((main/"protocol_frozen.json").read_text(encoding="utf-8"))
        for job in protocol["jobs"]:
            name=job["id"];folder=main/name
            if name in done or not (folder/"complete.json").exists():continue
            for source in sorted((folder/"latents").glob("client_*.npz")):
                target=out/name/(source.stem+".json")
                if not target.exists():save(target,run(source))
            done.append(name);save(out/"status.json",dict(state="waiting",completed_jobs=done))
            print(json.dumps(dict(event="whitening_complete",job=name)),flush=True)
        state=json.loads((main/"status.json").read_text(encoding="utf-8"))
        if state["state"] in ["complete","budget_stopped","failed"]:break
        time.sleep(20)
    save(out/"status.json",dict(state="complete",completed_jobs=done))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);p.add_argument("--hours",type=float,default=5.6)
    a=p.parse_args();main(a.root,a.hours)
