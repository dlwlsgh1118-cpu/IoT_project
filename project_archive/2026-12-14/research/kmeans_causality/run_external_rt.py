"""External geometry check on RT-IoT2022 with native numeric features.

This is a CENTRAL normal-only SAE representation check, not a federated FedMSE
replication. It intentionally uses an independent corpus and preserves all
prespecified settings. Training and model selection never read attack scores.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import time
import numpy as np
import torch
from analyze import fit_kmeans,squared_distances,auc

HERE=Path(__file__).resolve().parent
SOURCE=HERE/"evidence/branch/FedMSE/src/Model/Shrink_Autoencoder.py"
spec=importlib.util.spec_from_file_location("sae_external_geometry",SOURCE)
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
NORMAL={"Thing_Speak","MQTT_Publish","Wipro_bulb"}

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8");tmp.replace(path)

def prepare(source,out):
    cache=out/"prepared.npz"
    if cache.exists():return
    with source.open(newline="",encoding="utf-8-sig") as stream:
        reader=csv.DictReader(stream)
        fields=[f for f in reader.fieldnames if f not in ["","proto","service","Attack_type"]]
        normals=[];nl=[];normal_rows=[];attack_by_type={};counts={}
        for rowno,row in enumerate(reader):
            label=row["Attack_type"];counts[label]=counts.get(label,0)+1
            x=[float(row[f]) for f in fields]
            if label in NORMAL:
                normals.append(x);nl.append(label);normal_rows.append(rowno)
            else:attack_by_type.setdefault(label,[]).append((rowno,x))
    normal=np.array(normals,dtype=np.float64);label=np.array(nl);normal_rows=np.array(normal_rows)
    canonical=normal.copy();canonical[canonical==0]=0
    h=[hashlib.blake2b(x.astype("<f8").tobytes(),digest_size=16).hexdigest() for x in canonical]
    value=np.array([int(hashlib.blake2b(("20261130"+v).encode(),digest_size=8).hexdigest(),16)/2**64 for v in h])
    roles=np.searchsorted([.4,.5,.6,.7,1.],value)
    # Test normals remain entirely disjoint from train/validation/radius/calibration.
    role_hashes=[set(v for v,r in zip(h,roles) if r==i) for i in range(5)]
    for i in range(5):
        for j in range(i):assert role_hashes[i].isdisjoint(role_hashes[j])
    attack=[];al=[];attack_rows=[]
    for name,items in sorted(attack_by_type.items()):
        # Deterministic source-row sampling, including every rare attack.
        indices=sorted(range(len(items)),key=lambda i:hashlib.sha256(f"20261130/{items[i][0]}".encode()).digest())[:2000]
        for i in indices:
            rowno,x=items[i];attack.append(x);al.append(name);attack_rows.append(rowno)
    attack=np.array(attack,dtype=np.float64)
    assert np.isfinite(normal).all() and np.isfinite(attack).all()
    with cache.open("wb") as stream:
        np.savez_compressed(stream,normal=normal,normal_label=label,normal_source_row=normal_rows,roles=roles,
                            attack=attack,attack_label=np.array(al),attack_source_row=np.array(attack_rows))
    save(out/"data_manifest.json",dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
         fields=fields,numeric_features=len(fields),normal_names=sorted(NORMAL),original_counts=counts,
         attack_cap_per_type=2000,selected_attack_counts={name:al.count(name) for name in sorted(set(al))},
         role_counts={name:int((roles==i).sum()) for i,name in enumerate(["train","valid","radius","calibration","test"])},
         provenance="UCI 942, previously downloaded official archive. Dataset was used in earlier project exploration; this is a fresh, fixed hash-group split, not an untouched external confirmation dataset."))

def run_model(data,mode,lam,seed,folder,deadline,status):
    normal=data["normal"];roles=data["roles"]
    transform=lambda x:np.sign(x)*np.log1p(np.abs(x)) if mode=="signed_log_standard" else x
    raw=transform(normal);mean=raw[roles==0].mean(0);sd=raw[roles==0].std(0);sd=np.where(sd==0,1,sd)
    z=(raw-mean)/sd
    train=torch.tensor(z[roles==0],dtype=torch.float32);valid=torch.tensor(z[roles==1],dtype=torch.float32)
    torch.manual_seed(seed)
    model=original.Shrink_Autoencoder(input_dim=z.shape[1],output_dim=z.shape[1],hidden_neus=50,latent_dim=11,shrink_lambda=lam)
    opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    best=float("inf");best_state=None;worse=0;history=[]
    for ep in range(100):
        if time.time()>deadline:raise TimeoutError("External study budget reached")
        model.train()
        for i in range(0,len(train),128):
            opt.zero_grad(set_to_none=True);_,_,loss=model(train[i:i+128])
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite external training loss")
            loss.backward();opt.step()
        model.eval()
        with torch.no_grad():vl=float(model(valid)[2])
        history.append(vl)
        if vl<best:best=vl;best_state=copy.deepcopy(model.state_dict());worse=0
        else:worse+=1
        if worse>=10:break
    model.load_state_dict(best_state);model.eval()
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.numpy().tobytes())
    with torch.no_grad():latent=model.encoder(torch.tensor(z,dtype=torch.float32)).numpy().astype(np.float64)
    # Attack data enters ONLY after the representation and normal-only selection are frozen.
    with torch.no_grad():attack=model.encoder(torch.tensor((transform(data["attack"])-mean)/sd,dtype=torch.float32)).numpy().astype(np.float64)
    if not np.isfinite(latent).all() or not np.isfinite(attack).all():raise FloatingPointError("Nonfinite external latents")
    rows=[]
    for std in [False,True]:
        mu=latent[roles==0].mean(0);scale=latent[roles==0].std(0) if std else np.ones(11);scale=np.where(scale==0,1,scale)
        latent_s=(latent-mu)/scale;attack_s=(attack-mu)/scale
        ref=latent_s[roles==0];cal=latent_s[roles==3];test=latent_s[roles==4]
        nl=data["normal_label"][roles==4];al=data["attack_label"]
        for k in [1,2,3,4,6,8]:
            center=fit_kmeans(ref,k)
            cs=np.sqrt(squared_distances(cal,center).min(1));ns=np.sqrt(squared_distances(test,center).min(1));ats=np.sqrt(squared_distances(attack_s,center).min(1))
            threshold=float(np.quantile(cs,.95))
            attack_results={name:dict(n=int((al==name).sum()),auc=auc(ns,ats[al==name]),tpr=float((ats[al==name]>threshold).mean())) for name in np.unique(al)}
            normal_results={name:dict(n=int((nl==name).sum()),fpr=float((ns[nl==name]>threshold).mean()),auc=auc(ns[nl==name],ats)) for name in np.unique(nl)}
            rows.append(dict(mode=mode,shrink_lambda=lam,seed=seed,standardize=std,k=k,
                             pooled_auc=auc(ns,ats),macro_attack_auc=float(np.mean([v["auc"] for v in attack_results.values()])),
                             fpr=float((ns>threshold).mean()),pooled_tpr=float((ats>threshold).mean()),
                             macro_attack_tpr=float(np.mean([v["tpr"] for v in attack_results.values()])),
                             by_attack=attack_results,by_normal_mode=normal_results,weights_sha256=h.hexdigest(),epochs=len(history)))
    torch.save(dict(model_state=model.state_dict(),input_mean=mean,input_scale=sd,mode=mode,shrink_lambda=lam,seed=seed),folder/"model.pt")
    save(folder/"normal_validation_history.json",history);save(folder/"metrics.json",rows)
    save(folder/"complete.json",dict(weights_sha256=h.hexdigest(),rows=len(rows),seed=seed,mode=mode,shrink_lambda=lam))
    return rows

def main(root,hours):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    out=root/"external_rt_v1";out.mkdir(parents=True,exist_ok=True)
    queue=[dict(mode=mode,lam=lam,seed=seed) for mode in ["raw_standard","signed_log_standard"] for lam in [0.,1.,10.] for seed in [0,10000,20000]]
    protocol=dict(purpose="Independent-corpus frozen-head mechanism check; central SAE, not a federated numerical replication",
                  jobs=queue,split="Global exact-feature hash groups40/10/10/10/30: train/normal-valid/radius/normal-calibration/test",
                  architecture="Native numeric input dimension -> 50 -> 11 -> 50 -> native input; original norm SAE loss",
                  fixed_recipe="CPU, Adam1e-4, batch128, max100 epochs, normal-validation patience10, restore best normal-validation state",
                  heads="K1/2/3/4/6/8 x raw/standardized latent distance; NumPy k-means++, n_init10, seed42",
                  test_use="All prespecified candidates reported. No test-selected winner. Per-attack macro and pooled metrics both reported.",
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    frozen=out/"protocol_frozen.json"
    if frozen.exists():assert json.loads(frozen.read_text(encoding="utf-8"))["source_sha256"]==protocol["source_sha256"]
    else:save(frozen,protocol)
    source=Path(r"C:\Users\dlwls\LocalProjects\fedmse\external_data\rt_iot2022\unpacked_v1\RT_IOT2022")
    prepare(source,out);data=np.load(out/"prepared.npz",allow_pickle=False)
    deadline=time.time()+hours*3600;all_rows=[];completed=0
    try:
        for i,job in enumerate(queue):
            folder=out/f"job_{i:02d}";folder.mkdir(exist_ok=True)
            if (folder/"complete.json").exists():rows=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
            else:
                save(out/"status.json",dict(state="running",job=i,config=job,completed=completed))
                rows=run_model(data,job["mode"],job["lam"],job["seed"],folder,deadline,None)
            completed+=1;all_rows.extend(rows)
            save(out/"all_metrics.json",all_rows)
            print(json.dumps(dict(event="external_job_complete",job=i,config=job)),flush=True)
        save(out/"status.json",dict(state="complete",completed=completed,rows=len(all_rows)))
    except TimeoutError as exc:save(out/"status.json",dict(state="budget_stopped",completed=completed,reason=str(exc)))
    except BaseException as exc:
        save(out/"status.json",dict(state="failed",completed=completed,reason=repr(exc)));raise

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--hours",type=float,default=3.)
    a=p.parse_args();main(a.root,a.hours)
