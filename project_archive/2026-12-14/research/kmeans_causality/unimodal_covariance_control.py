"""A single-Gaussian intervention: K gains need not imply multiple modes."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np
from analyze import fit_kmeans, squared_distances, auc
from covariance_prototype import CovariancePrototype

HERE=Path(__file__).resolve().parent


def main():
    out=HERE/"results"
    sources={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
             ["unimodal_covariance_control.py","covariance_prototype.py","analyze.py"]}
    frozen=out/"unimodal_covariance_plan.json"
    design=dict(correlations=[0.,.9,.99],seeds=list(range(10)),train=2000,test_normal=3000,test_attack=3000,
                normal="Exactly one zero-mean Gaussian, covariance [[1,rho],[rho,1]]. Marginal variances fixed.",
                attack="Same Gaussian at minor-direction unit vector, isotropic sd=.08; fixed across covariance interventions.",
                heads="std K1/K3 and raw full-covariance alpha.1 K1/K3; no radius correction",sources=sources,
                status="Exploratory synthetic mechanism control after real covariance results. Not measured N-BaIoT performance.")
    if frozen.exists():
        assert json.loads(frozen.read_text(encoding="utf-8"))["sources"]==sources
    else:
        frozen.write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**design),indent=2),encoding="utf-8")
    records=[]
    for seed in range(10):
        rng=np.random.default_rng(17022+seed)
        base_train=rng.normal(size=(2000,2));base_normal=rng.normal(size=(3000,2))
        attack=rng.normal(size=(3000,2))*.08+np.array([1.,-1.])/np.sqrt(2)
        for rho in [0.,.9,.99]:
            root=np.linalg.cholesky(np.array([[1.,rho],[rho,1.]]))
            train=base_train@root.T;normal=base_normal@root.T
            mu=train.mean(0);sd=train.std(0)
            for k in [1,3]:
                c=fit_kmeans((train-mu)/sd,k)
                s=lambda x:np.sqrt(squared_distances((x-mu)/sd,c).min(1))
                records.append(dict(seed=seed,correlation=rho,metric="diagonal_standardization",k=k,auc=auc(s(normal),s(attack))))
                head=CovariancePrototype(k=k,alpha=.1).fit(train)
                records.append(dict(seed=seed,correlation=rho,metric="raw_full_covariance_alpha.1",k=k,auc=auc(head.score(normal),head.score(attack))))
    summary=[]
    for rho in [0.,.9,.99]:
        row=dict(correlation=rho)
        for metric,label in [("diagonal_standardization","std"),("raw_full_covariance_alpha.1","cov")]:
            for k in [1,3]:
                values=[r["auc"] for r in records if r["correlation"]==rho and r["metric"]==metric and r["k"]==k]
                row[f"{label}_K{k}_auc"]=float(np.mean(values))
            row[f"{label}_K_effect"]=row[f"{label}_K3_auc"]-row[f"{label}_K1_auc"]
        summary.append(row)
    result=dict(design=design,summary=summary,records=records,
                interpretation="AUC gains for one Gaussian are a counterexample to inferring multimodality from K gain alone. Correlation intervention also changes relative attack separation; no universal detector superiority follows.")
    (out/"unimodal_covariance_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
