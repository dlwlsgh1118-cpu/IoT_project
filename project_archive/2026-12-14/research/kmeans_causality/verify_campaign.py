"""Independent data, frozen-weight, forward-pass and metric checks."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from analyze import auc,fit_kmeans,squared_distances

HERE=Path(__file__).resolve().parent

def whash(state):
    h=hashlib.sha256()
    for key,value in state.items():h.update(key.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()

def main(root):
    torch.set_num_threads(1)
    campaign=root/"campaign_v1";p=json.loads((campaign/"protocol_frozen.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((HERE/"run_real_campaign.py").read_bytes()).hexdigest()==p["campaign_sha256"]
    sources=[Path("run_real_campaign.py"),Path("analyze.py"),Path("evidence/branch/FedMSE/src/Model/Shrink_Autoencoder.py")]
    for relative in sources:
        assert (HERE/relative).read_bytes()==(campaign/"source_snapshot"/relative).read_bytes(),f"Frozen dependency changed: {relative}"
    assert hashlib.sha256((HERE/sources[-1]).read_bytes()).hexdigest()==p["source_sha256"]
    manifest=json.loads((root/"data/extraction_manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path=root/"data"/entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"]
    complete=[];forward_errors=[];brute_errors=[];covariance_cross_errors=[]
    for job in p["jobs"]:
        folder=campaign/job["id"]
        if not (folder/"complete.json").exists():continue
        done=json.loads((folder/"complete.json").read_text(encoding="utf-8"))
        ckpt=torch.load(folder/"resume.pt",map_location="cpu",weights_only=False)
        assert ckpt["round"]==20 and ckpt["job"]==job and whash(ckpt["state"])==done["weights_sha256"]
        main_metrics=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        for cid in range(1,11):
            check=root/"whitening_control_v1"/job["id"]/f"client_{cid:02d}.json"
            if not check.exists():continue
            white=json.loads(check.read_text(encoding="utf-8"))
            for std in [False,True]:
                direct=next(r["combined_auc"] for r in main_metrics if r["client"]==cid and r["method"]=="mahalanobis_shrink" and r["standardize"]==std)
                whitened=next(r["auc"] for r in white if r["k"]==1 and r["standardize"]==std and r["covariance_shrinkage"]==.1)
                error=abs(direct-whitened);covariance_cross_errors.append(error)
                assert error<2e-5,"Direct quadratic and whitened Euclidean AUC disagree"
        ids=json.loads((folder/"split_ids.json").read_text(encoding="utf-8"))
        # Independent NumPy implementation of the encoder on original CSV rows.
        state={k:v.numpy() for k,v in ckpt["state"].items()}
        for cid in [1,10]:
            a=np.load(folder/"latents"/f"client_{cid:02d}.npz",allow_pickle=False)
            raw=np.loadtxt(root/"data"/job["domain"]/f"Client-{cid}/normal/data.csv",delimiter=",")
            idx=ids[str(cid)]["train"][:8]
            x=((raw[idx]-a["input_mean"])/a["input_scale"]).astype(np.float32)
            hidden=np.maximum(x@state["encoder.encoder_network.0.weight"].T+state["encoder.encoder_network.0.bias"],0)
            latent=hidden@state["encoder.encoder_network.2.weight"].T+state["encoder.encoder_network.2.bias"]
            error=float(np.abs(latent-a["train"][:len(idx)]).max());forward_errors.append(error)
            assert error<1e-5
            # Brute-force AUC on a fixed subset, independent of the sorted search.
            train=a["train"];sd=train.std(0);sd=np.where(sd==0,1,sd);mu=train.mean(0)
            z=(train-mu)/sd;c=fit_kmeans(z,3)
            normal=np.concatenate([a["test_old"],a["test_new"]])[:100]
            attack=a["attack"][:100]
            ns=np.sqrt(squared_distances((normal-mu)/sd,c).min(1));ats=np.sqrt(squared_distances((attack-mu)/sd,c).min(1))
            difference=ats[:,None]-ns[None,:]
            brute=float(((difference>0)+.5*(difference==0)).mean())
            brute_errors.append(abs(brute-auc(ns,ats)));assert abs(brute-auc(ns,ats))<1e-12
        complete.append(job["id"])
    # Translation / positive uniform scale invariance on a controlled point set.
    rng=np.random.default_rng(818)
    x=np.r_[rng.normal([-2,0],.3,(100,2)),rng.normal([2,0],.3,(100,2))]
    q=rng.normal(size=(150,2));c=fit_kmeans(x,3)
    original=np.sqrt(squared_distances(q,c).min(1))
    scaled=np.sqrt(squared_distances(.2*q+10,fit_kmeans(.2*x+10,3)).min(1))/.2
    assert np.allclose(original,scaled,rtol=1e-9,atol=1e-9)
    candidate_check=None
    candidate_plan=root/"covariance_prototype_v1/plan_frozen.json"
    if candidate_plan.exists():
        candidate=json.loads(candidate_plan.read_text(encoding="utf-8"))
        for name,digest in candidate["sources"].items():
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==digest
        outcomes=json.loads((HERE/"results/covariance_prototype_summary.json").read_text(encoding="utf-8"))
        assert outcomes["models"]==18 and outcomes["records"]==720
        assert outcomes["full_refit_rotation_comparisons"]==1200
        assert outcomes["max_relative_rotation_score_error"]<1e-7
        assert outcomes["max_previous_whitening_auc_error"]<2e-5
        candidate_check=dict(frozen_source_files=len(candidate["sources"]),models=outcomes["models"],
                             rotation_comparisons=outcomes["full_refit_rotation_comparisons"],
                             max_relative_rotation_score_error=outcomes["max_relative_rotation_score_error"])
    result=dict(completed_models_checked=len(complete),jobs=complete,data_files_sha256_checked=len(manifest["files"]),
                max_independent_numpy_encoder_error=max(forward_errors,default=None),
                max_sorted_vs_brute_force_auc_error=max(brute_errors,default=None),
                covariance_quadratic_vs_whitened_comparisons=len(covariance_cross_errors),
                max_covariance_quadratic_vs_whitened_auc_error=max(covariance_cross_errors,default=None),
                uniform_scale_and_translation_invariance=True,source_frozen_hash_matches=True,frozen_source_files_checked=len(sources),
                covariance_prototype_check=candidate_check)
    (HERE/"results/verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,required=True);main(a.parse_args().root)
