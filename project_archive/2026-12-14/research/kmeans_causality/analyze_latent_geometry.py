"""Post-hoc normal-only diagnostics of latent covariance and effective rank."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def analyze(root,quiet=False):
    campaign=root/"campaign_v1";protocol=json.loads((campaign/"protocol_frozen.json").read_text(encoding="utf-8"));rows=[]
    input_audit=[];checked=set();raw_cache={}
    for job in protocol["jobs"]:
        folder=campaign/job["id"]
        if not (folder/"complete.json").exists():continue
        metrics=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        ids=json.loads((folder/"split_ids.json").read_text(encoding="utf-8"))
        for path in sorted((folder/"latents").glob("client_*.npz")):
            with np.load(path,allow_pickle=False) as data:x=data["train"]
            sd=x.std(0);active=sd>0;z=(x[:,active]-x[:,active].mean(0))/sd[active]
            cov=z.T@z/len(z);ev=np.maximum(np.linalg.eigvalsh(cov),0)
            effective=float(ev.sum()**2/(ev@ev)) if ev@ev>0 else 0.
            off=np.abs(cov[~np.eye(len(cov),dtype=bool)])
            cid=int(path.stem.split("_")[-1]);a={r["k"]:r for r in metrics if r["client"]==cid and r["method"]=="kmeans" and r["standardize"] and r["k"] in [1,3]}
            key=(job["domain"],job["split"],cid)
            if key not in checked:
                cache_key=(job["domain"],cid)
                if cache_key not in raw_cache:raw_cache[cache_key]=np.loadtxt(root/"data"/job["domain"]/f"Client-{cid}/normal/data.csv",delimiter=",")
                raw=raw_cache[cache_key];train=raw[ids[str(cid)]["train"]];valid=raw[ids[str(cid)]["valid"]]
                mu=train.mean(0);var=train.var(0);eps=np.finfo(float).eps
                bound=len(train)*eps*var+(len(train)*mu*eps)**2
                near_constant=(var<=bound)&(var>0);scale=np.where(var==0,1,np.sqrt(var));normalized=(valid-mu)/scale
                input_audit.append(dict(domain=job["domain"],split=job["split"],client=cid,
                     near_constant_nonzero_features=int(near_constant.sum()),max_abs_standardized_validation=float(np.abs(normalized).max()),
                     mean_squared_standardized_validation=float(np.mean(normalized**2))))
                checked.add(key)
            rows.append(dict(job=job["id"],domain=job["domain"],semantics=job["semantics"],kind=job["kind"],shrink_lambda=job["lambda"],
                             split=job["split"],seed=job["seed"],client=cid,n_train=len(x),active_dimensions=int(active.sum()),
                             covariance_effective_rank=effective,mean_abs_offdiagonal_correlation=float(off.mean()) if len(off) else 0.,
                             largest_eigenvalue_fraction=float(ev.max()/ev.sum()) if ev.sum() else 0.,
                             normal_latent_total_variance=float(x.var(0).sum()),
                             standardized_K_gain=a[3]["combined_auc"]-a[1]["combined_auc"]))
    groups=[]
    for key in sorted({(r["domain"],r["semantics"],r["kind"],r["shrink_lambda"]) for r in rows}):
        a=[r for r in rows if (r["domain"],r["semantics"],r["kind"],r["shrink_lambda"])==key]
        groups.append(dict(domain=key[0],semantics=key[1],kind=key[2],shrink_lambda=key[3],n_client_models=len(a),
                           mean_effective_rank=float(np.mean([r["covariance_effective_rank"] for r in a])),
                           median_effective_rank=float(np.median([r["covariance_effective_rank"] for r in a])),
                           mean_abs_correlation=float(np.mean([r["mean_abs_offdiagonal_correlation"] for r in a]))))
    result=dict(analysis="Post-hoc normal-only covariance diagnostics; effective rank is not a modality test.",
                rows=rows,groups=groups,definition="r_eff=tr(C)^2/tr(C^2), C=normal standardized latent covariance",
                input_standardization_audit=input_audit,
                total_near_constant_nonzero_features=sum(r["near_constant_nonzero_features"] for r in input_audit),
                max_abs_standardized_validation=max((r["max_abs_standardized_validation"] for r in input_audit),default=None))
    out=HERE/"results";(out/"geometry_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if rows:
        with (out/"latent_geometry.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if not quiet:print(json.dumps(groups,indent=2))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);analyze(p.parse_args().root)
