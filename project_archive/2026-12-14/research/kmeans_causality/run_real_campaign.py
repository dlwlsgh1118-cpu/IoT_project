"""Resumable, normal-only FedMSE training and frozen-head causal ablations.

This is a new controlled experiment, not a bitwise replay of the team's runs.
It uses the exported original SAE class; no upstream source is changed.
Only torch + NumPy are required (the installed SciPy TNC DLL is unavailable).
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import random
import sys
import time
import traceback
import numpy as np
import torch
from analyze import fit_kmeans, squared_distances, auc

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "evidence/branch/FedMSE/src/Model/Shrink_Autoencoder.py"
spec = importlib.util.spec_from_file_location("original_sae_for_causal_study", SOURCE)
original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def feature_hashes(x):
    canonical = np.array(x, dtype="<f8", order="C", copy=True)
    canonical[canonical == 0] = 0  # normalize negative zero
    return [hashlib.blake2b(row.tobytes(), digest_size=16).hexdigest() for row in canonical]

def source_matrix(path):
    x = np.loadtxt(path, delimiter=",", ndmin=2)
    if x.shape[1] != 115 or not np.isfinite(x).all():
        raise ValueError(f"Invalid source CSV: {path}")
    return x

def make_clients(data, domain, split_seed):
    roles = ["train", "valid", "server_dev", "radius", "calibration", "test_old"]
    boundaries = np.array([.4, .5, .7, .8, .9, 1.])
    clients, forbidden = [], set()
    for cid in range(1, 11):
        base = data / domain / f"Client-{cid}"
        x = source_matrix(base / "normal/data.csv")
        hashes = feature_hashes(x)
        values = np.array([int(hashlib.blake2b((str(split_seed)+h).encode(), digest_size=8).hexdigest(),16)/2**64 for h in hashes])
        assignment = np.searchsorted(boundaries, values)
        c = {"id": cid, "base": base, "source_normal_rows": len(x), "roles": {}, "feature_hashes": {}}
        for i, role in enumerate(roles):
            mask = assignment == i
            c[role+"_raw"] = x[mask]
            c["roles"][role] = np.flatnonzero(mask).tolist()
            c["feature_hashes"][role] = [h for h, m in zip(hashes,mask) if m]
            if role != "test_old":
                forbidden.update(c["feature_hashes"][role])
            if len(c[role+"_raw"]) < 10:
                raise ValueError(f"Too few {role} rows for client {cid}")
        c["mean"] = c["train_raw"].mean(0)
        scale = c["train_raw"].std(0)
        c["scale"] = np.where(scale == 0, 1, scale)
        for role in roles:
            c[role] = (c[role+"_raw"]-c["mean"])/c["scale"]
        clients.append(c)
    # The hash split is GLOBAL within a corpus, including duplicate rows across clients.
    seen = {r:set(h for c in clients for h in c["feature_hashes"][r]) for r in roles}
    for i, role in enumerate(roles):
        for other in roles[i+1:]:
            assert seen[role].isdisjoint(seen[other]), "Exact-feature split leakage"
    for c in clients:
        c["forbidden_hashes"] = forbidden
    return clients

class StudySAE(original.Shrink_Autoencoder):
    def __init__(self, kind="norm", lam=10.):
        self.kind = kind
        super().__init__(input_dim=115, output_dim=115, hidden_neus=50, latent_dim=11, shrink_lambda=lam)
    def shrink_loss(self, input, output, latent):
        penalty = latent.square().sum(1).mean() if self.kind == "squared" else torch.linalg.vector_norm(latent, dim=1).mean()
        return (input-output).square().mean()+self.shrink_lambda*penalty

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def weights_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def tensor(x):
    return torch.tensor(x, dtype=torch.float32, device="cuda")

def local_train(model, c, epochs, lr, seed):
    seed_all(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, v = c["train_tensor"], c["valid_tensor"]
    best, worse, epochs_done = float("inf"), 0, 0
    for ep in range(epochs):
        model.train()
        for start in range(0, len(x), 12):
            opt.zero_grad(set_to_none=True)
            _, _, loss = model(x[start:start+12])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite local loss")
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            # Match original unweighted mean of validation batch losses.
            vl = float(torch.stack([model(v[i:i+12])[2] for i in range(0,len(v),12)]).mean())
        epochs_done = ep+1
        if vl < best:
            best, worse = vl, 0
        else:
            worse += 1
        if worse >= 3:
            break
    # As in the original ClientTrainer, return final local state, not saved best state.
    return epochs_done, vl

def train_model(clients, job, folder, status, deadline, smoke=False):
    for c in clients:
        c["train_tensor"], c["valid_tensor"] = tensor(c["train"]), tensor(c["valid"])
    seed_all(job["seed"])
    model = StudySAE(job["kind"], job["lambda"]).cuda()
    balanced_count = min(len(c["server_dev_raw"]) for c in clients)
    server = np.concatenate([c["server_dev_raw"][:balanced_count] for c in clients])
    mean, sd = server.mean(0), server.std(0)
    server = tensor((server-mean)/np.where(sd==0,1,sd))
    checkpoint = folder / "resume.pt"
    history, start_round = [], 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert saved["job"] == job
        model.load_state_dict(saved["state"])
        history, start_round = saved["history"], saved["round"]
    rounds, epochs = (1,2) if smoke else (20,100)
    for rnd in range(start_round, rounds):
        if time.time() > deadline:
            raise TimeoutError("Study deadline reached at a saved round boundary")
        selected = random.Random(job["seed"]+rnd*17011).sample(range(len(clients)), max(1,len(clients)//2))
        snapshot = copy.deepcopy(model.state_dict())
        local_states, inverse_errors, epoch_counts = [], [], []
        started = time.perf_counter()
        for cid in selected:
            c = clients[cid]
            status(state="training", job=job, round=rnd+1, client=c["id"], local_epochs=epochs)
            if job["semantics"] == "parallel":
                local = StudySAE(job["kind"],job["lambda"]).cuda(); local.load_state_dict(snapshot)
            else:
                local = model
            count, vl = local_train(local,c,epochs,1e-5,job["seed"]+rnd*1000+cid)
            with torch.no_grad():
                mse = float((local(server)[1]-server).square().mean())
            local_states.append(copy.deepcopy(local.state_dict()))
            inverse_errors.append(1/max(mse,1e-12)); epoch_counts.append(count)
        weights = np.array(inverse_errors)/sum(inverse_errors)
        state = {key:sum(float(w)*st[key] for w,st in zip(weights,local_states)) for key in snapshot}
        model.load_state_dict(state); model.eval()
        with torch.no_grad():
            normal_valid = float(np.mean([float(model(c["valid_tensor"])[2]) for c in clients]))
        rec = dict(round=rnd+1,selected=[clients[i]["id"] for i in selected],local_epochs=epoch_counts,
                   normal_validation_loss=normal_valid,seconds=time.perf_counter()-started,
                   weights_sha256=weights_hash(model),mse_weights=weights.tolist())
        history.append(rec)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(job=job,round=rnd+1,history=history,state={k:v.detach().cpu() for k,v in model.state_dict().items()}),tmp)
        tmp.replace(checkpoint); atomic(folder/"history.json",history)
        print(json.dumps({"event":"round_complete","job":job["id"],**rec}),flush=True)
    for c in clients:
        del c["train_tensor"],c["valid_tensor"]
    return model,history

def encode(model,x):
    with torch.no_grad():
        result = np.concatenate([model.encoder(tensor(x[i:i+2048])).cpu().numpy() for i in range(0,len(x),2048)])
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite latent array")
    return result.astype(np.float64)

def materialize_latents(model, clients, folder):
    count_rows=[]
    for c in clients:
        output = folder / f"client_{c['id']:02d}.npz"
        if output.exists():
            continue
        d={role:encode(model,c[role]) for role in ["train","radius","calibration","test_old"]}
        raw_new=source_matrix(c["base"] / "test_normal/data.csv")
        hashes=feature_hashes(raw_new)
        keep=np.array([h not in c["forbidden_hashes"] for h in hashes])
        raw_attack=source_matrix(c["base"] / "abnormal/data.csv")
        if not keep.any():raise ValueError("All new-normal rows overlap training materials")
        d["test_new"]=encode(model,(raw_new[keep]-c["mean"])/c["scale"])
        d["attack"]=encode(model,(raw_attack-c["mean"])/c["scale"])
        d["input_mean"],d["input_scale"]=c["mean"],c["scale"]
        tmp=output.with_suffix(".npz.tmp")
        with tmp.open("wb") as stream:np.savez_compressed(stream,**d)
        tmp.replace(output)
        row=dict(client=c["id"],rows={k:len(v) for k,v in d.items() if k not in ["input_mean","input_scale"]},
                 new_normal_overlap_removed=int((~keep).sum()),new_normal_source_rows=len(raw_new),
                 attack_exact_matches_training=int(sum(h in c["forbidden_hashes"] for h in feature_hashes(raw_attack))))
        count_rows.append(row)
    if count_rows:atomic(folder/"row_counts.json",count_rows)

def logsumexp(x,axis):
    m=x.max(axis=axis,keepdims=True)
    return (m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))).squeeze(axis)

def fit_diag_gmm(x,k):
    centers=fit_kmeans(x,k,n_init=10)
    labels=squared_distances(x,centers).argmin(1)
    floor=np.maximum(x.var(0)*1e-5,1e-12)
    var=np.array([x[labels==i].var(0) if (labels==i).sum()>1 else x.var(0) for i in range(k)])+floor
    pi=np.maximum(np.bincount(labels,minlength=k)/len(x),1e-8);pi/=pi.sum()
    prev=-np.inf
    for _ in range(100):
        logp=np.log(pi)[None,:]-.5*(np.log(2*np.pi*var)[None,:,:]+(x[:,None,:]-centers[None,:,:])**2/var[None,:,:]).sum(2)
        total=logsumexp(logp,1)
        resp=np.exp(logp-total[:,None]);weights=resp.sum(0)+1e-8
        centers=(resp.T@x)/weights[:,None]
        var=np.array([(resp[:,i,None]*(x-centers[i])**2).sum(0)/weights[i] for i in range(k)])+floor
        pi=weights/weights.sum()
        if total.mean()-prev < 1e-7:break
        prev=total.mean()
    return lambda y:-logsumexp(np.log(pi)[None,:]-.5*(np.log(2*np.pi*var)[None,:,:]+(y[:,None,:]-centers[None,:,:])**2/var[None,:,:]).sum(2),1)

def silhouette_small(x,centers):
    if len(centers)==1:return None
    rng=np.random.default_rng(811);x=x[rng.choice(len(x),min(256,len(x)),replace=False)]
    labels=squared_distances(x,centers).argmin(1)
    dist=np.sqrt(squared_distances(x,x));values=[]
    for i,label in enumerate(labels):
        own=labels==label;other=[j for j in range(len(centers)) if j!=label and np.any(labels==j)]
        if own.sum()<2 or not other:values.append(0.);continue
        a=dist[i,own].sum()/(own.sum()-1);b=min(dist[i,labels==j].mean() for j in other)
        values.append((b-a)/max(a,b,1e-12))
    return float(np.mean(values))

def metrics(scores,calibration):
    cal=scores[calibration]
    r={}
    for pool in ["test_old","test_new","combined"]:
        normal=np.concatenate([scores["test_old"],scores["test_new"]]) if pool=="combined" else scores[pool]
        r[pool+"_auc"]=auc(normal,scores["attack"])
        for alpha in [.05,.01]:
            threshold=float(np.quantile(cal,1-alpha))
            suffix=str(int(alpha*100))
            r[pool+"_fpr_cal"+suffix]=float((normal>threshold).mean())
            r[pool+"_tpr_cal"+suffix]=float((scores["attack"]>threshold).mean())
    return r

def evaluate_client(path,job):
    arrays=np.load(path,allow_pickle=False)
    data={k:arrays[k] for k in ["train","radius","calibration","test_old","test_new","attack"]}
    rows=[];cid=int(path.stem.split("_")[-1])
    for std in [False,True]:
        mean=data["train"].mean(0)
        scale=data["train"].std(0) if std else np.ones(11)
        scale=np.where(scale==0,1,scale)
        z={k:(v-mean)/scale for k,v in data.items()}
        tss=float(((z["train"]-z["train"].mean(0))**2).sum())
        for k in [1,2,3,4,6,8]:
            centers=fit_kmeans(z["train"],k,n_init=10)
            score={role:np.sqrt(squared_distances(x,centers).min(1)) for role,x in z.items()}
            if not all(np.isfinite(v).all() for v in score.values()):raise FloatingPointError("Nonfinite scores")
            labels=squared_distances(z["train"],centers).argmin(1)
            row=dict(job=job["id"],domain=job["domain"],seed=job["seed"],split=job["split"],semantics=job["semantics"],
                     kind=job["kind"],shrink_lambda=job["lambda"],client=cid,method="kmeans",standardize=std,k=k,
                     rho=1-float((score["train"]**2).sum())/tss if tss else 0,
                     silhouette=silhouette_small(z["train"],centers),cluster_min=int(np.bincount(labels,minlength=k).min()),
                     **metrics(score,"calibration"))
            rows.append(row)
            if k==3:
                # Radius scales learned ONLY from a separate normal role.
                rd=np.sqrt(squared_distances(z["radius"],centers));lab=rd.argmin(1)
                pooled=max(float(np.quantile(rd.min(1),.95)),1e-8)
                radii=[]
                for j in range(k):
                    v=rd[lab==j,j];n=len(v)
                    local=float(np.quantile(v,.95)) if n else pooled
                    weight=n/(n+30.)
                    radii.append(max(weight*local+(1-weight)*pooled,pooled*.05))
                score_r={role:(np.sqrt(squared_distances(x,centers))/radii).min(1) for role,x in z.items()}
                rows.append(dict(row,method="radius_shrink",**metrics(score_r,"calibration")))
        gmm=fit_diag_gmm(z["train"],3)
        score_g={role:gmm(x) for role,x in z.items()}
        rows.append(dict(row,method="diag_gmm",k=3,rho=None,silhouette=None,cluster_min=None,**metrics(score_g,"calibration")))
        cov=np.cov(z["train"],rowvar=False,bias=True);cov=.9*cov+.1*np.trace(cov)/len(cov)*np.eye(len(cov))
        inv=np.linalg.pinv(cov,rcond=1e-10)
        score_m={role:np.einsum("ni,ij,nj->n",x,inv,x) for role,x in z.items()}
        rows.append(dict(row,method="mahalanobis_shrink",k=1,rho=None,silhouette=None,cluster_min=None,**metrics(score_m,"calibration")))
    return rows

def jobs():
    result=[]
    for semantics in ["serial","parallel"]:
        for split in [20261130,20261201,20261202]:
            for seed in [0,10000,20000]:
                result.append(dict(domain="noniid-10-Client_Data",semantics=semantics,split=split,seed=seed,kind="norm",**{"lambda":10.}))
    for domain,kind,lam in [("IID-10-Client_Data","norm",10.),("noniid-10-Client_Data","squared",10.),
                             ("noniid-10-Client_Data","norm",0.),("noniid-10-Client_Data","norm",1.),("noniid-10-Client_Data","norm",30.)]:
        for seed in [0,10000,20000]:
            result.append(dict(domain=domain,semantics="parallel",split=20261130,seed=seed,kind=kind,**{"lambda":lam}))
    for i,j in enumerate(result):j["id"]=f"job_{i:02d}"
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--hours",type=float,default=5.5);parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args();root=args.root.resolve();out=root/("smoke" if args.smoke else "campaign_v1")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for this bounded overnight campaign")
    deadline=time.time()+args.hours*3600
    queue=jobs()[:1] if args.smoke else jobs()
    protocol=dict(version=1,created_utc=now(),jobs=queue,primary="raw K3 minus raw K1 and standardized K3 minus standardized K1",
                  original_branch_contrast="raw K3 minus standardized K1; confounded by metric scaling",
                  fixed_endpoints="Round 20, 100 local epochs maximum, patience3 per client; never select rounds with test AUC",
                  split="Global feature-hash groups: train40%, validation10%, server-dev20%, radius10%, threshold-calibration10%, old-test10%",
                  independent_feature_roles=True,duplicate_policy="Exact normal features always stay in one role across clients. New-normal rows matching any non-test normal role are removed.",
                  calibration="Thresholds fixed by independent normal q95/q99; test old/new FPR reported separately",
                  representation="Original 115-50-11 SAE; norm loss and explicitly labeled squared/lambda controls; MSEAvg. Parallel and upstream sequential semantics are distinct factors.",
                  backend="Inspectable NumPy Lloyd k-means++, 10 restarts, seed42; not bitwise sklearn KMeans",
                  candidates="K1/2/3/4/6/8 x raw/std; K3 shrinkage-radius (n/(n+30)); diagonal-GMM3; covariance shrinkage0.1",
                  selection="No test-based candidate selection. All predefined outcomes retained; exploratory secondary methods are labeled.",
                  data_notice="Prepared N-BaIoT virtual clients. IID/Non-IID folder names retained. No physical-device causality or external-dataset generalization is asserted.",
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),campaign_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  numpy=np.__version__,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    frozen=out/"protocol_frozen.json"
    if frozen.exists():
        old=json.loads(frozen.read_text(encoding="utf-8"))
        assert old["jobs"]==queue and old["campaign_sha256"]==protocol["campaign_sha256"], "Frozen campaign changed"
    else:
        atomic(frozen,protocol)
        snapshot=out/"source_snapshot";snapshot.mkdir(exist_ok=True)
        for src in [Path(__file__),HERE/"analyze.py",SOURCE]:
            target=snapshot/src.relative_to(HERE)
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(src.read_bytes())
        atomic(out/"input_archive_manifest.json",json.loads((root/"data/extraction_manifest.json").read_text(encoding="utf-8")))
    def status(**kw):atomic(out/"status.json",dict(updated_utc=now(),pid=os.getpid(),**kw))
    done=[]
    try:
        for job in queue:
            folder=out/job["id"];folder.mkdir(exist_ok=True)
            if (folder/"complete.json").exists():done.append(job["id"]);continue
            if time.time()>deadline:break
            status(state="preparing",job=job,completed=done)
            clients=make_clients(root/"data",job["domain"],job["split"])
            if args.smoke:clients=clients[:2]
            atomic(folder/"split_ids.json",{str(c["id"]):c["roles"] for c in clients})
            model,history=train_model(clients,job,folder,status,deadline,args.smoke)
            status(state="encoding_frozen_model",job=job,weights_sha256=weights_hash(model))
            latent=folder/"latents";latent.mkdir(exist_ok=True)
            materialize_latents(model,clients,latent)
            all_rows=[]
            for path in sorted(latent.glob("client_*.npz")):
                status(state="head_ablation",job=job,client=path.stem)
                target=folder/(path.stem+"_metrics.json")
                if target.exists():rows=json.loads(target.read_text(encoding="utf-8"))
                else:rows=evaluate_client(path,job);atomic(target,rows)
                all_rows.extend(rows)
            atomic(folder/"metrics.json",all_rows)
            atomic(folder/"complete.json",dict(completed_utc=now(),job=job,rows=len(all_rows),weights_sha256=weights_hash(model),rounds=len(history)))
            done.append(job["id"]);status(state="job_complete",job=job,completed=done)
            print(json.dumps({"event":"job_complete","job":job["id"],"rows":len(all_rows),"completed":len(done)}),flush=True)
            del model,clients;torch.cuda.empty_cache()
        status(state="complete" if len(done)==len(queue) else "budget_stopped",completed=done,total=len(queue))
    except TimeoutError as exc:
        status(state="budget_stopped",completed=done,total=len(queue),reason=str(exc))
    except BaseException as exc:
        status(state="failed",completed=done,error=repr(exc));traceback.print_exc();raise

if __name__=="__main__":main()
