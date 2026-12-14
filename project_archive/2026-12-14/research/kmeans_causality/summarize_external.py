"""Aggregate every predefined external-corpus contrast and attack breakdown."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def main(root):
    source=root/"external_rt_v1"
    if not (source/"all_metrics.json").exists():return
    rows=json.loads((source/"all_metrics.json").read_text(encoding="utf-8"))
    summary=[];contrasts=[]
    for mode,lam in sorted({(r["mode"],r["shrink_lambda"]) for r in rows}):
        g=[r for r in rows if r["mode"]==mode and r["shrink_lambda"]==lam]
        for std,k in sorted({(r["standardize"],r["k"]) for r in g}):
            a=[r for r in g if r["standardize"]==std and r["k"]==k]
            d=dict(mode=mode,shrink_lambda=lam,standardize=std,k=k,n=len(a))
            for metric in ["pooled_auc","macro_attack_auc","fpr","pooled_tpr","macro_attack_tpr"]:
                v=np.array([r[metric] for r in a]);d[metric]=float(v.mean());d[metric+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else None
            d["by_attack"]={name:{metric:float(np.mean([r["by_attack"][name][metric] for r in a])) for metric in ["n","auc","tpr"]} for name in a[0]["by_attack"]}
            d["by_normal_mode"]={name:{metric:float(np.mean([r["by_normal_mode"][name][metric] for r in a])) for metric in ["n","fpr","auc"]} for name in a[0]["by_normal_mode"]}
            summary.append(d)
        for seed in sorted({r["seed"] for r in g}):
            v={(r["standardize"],r["k"]):r for r in g if r["seed"]==seed}
            contrasts.append(dict(mode=mode,shrink_lambda=lam,seed=seed,
                                  K_effect_raw=v[False,3]["pooled_auc"]-v[False,1]["pooled_auc"],
                                  K_effect_std=v[True,3]["pooled_auc"]-v[True,1]["pooled_auc"],
                                  metric_effect_K1=v[False,1]["pooled_auc"]-v[True,1]["pooled_auc"],
                                  branch_total=v[False,3]["pooled_auc"]-v[True,1]["pooled_auc"]))
    result=dict(method="Central normal-only SAE on RT-IoT2022, not a federated FedMSE reproduction",completed_models=len({(r["mode"],r["shrink_lambda"],r["seed"]) for r in rows}),
                rows=len(rows),summary=summary,contrasts=contrasts,data_manifest=json.loads((source/"data_manifest.json").read_text(encoding="utf-8")))
    target=HERE/"results/external_summary.json";target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps([dict(mode=mode,shrink_lambda=lam,
                           K_effect_raw=float(np.mean([r["K_effect_raw"] for r in contrasts if r["mode"]==mode and r["shrink_lambda"]==lam])),
                           K_effect_std=float(np.mean([r["K_effect_std"] for r in contrasts if r["mode"]==mode and r["shrink_lambda"]==lam])))
                      for mode,lam in sorted({(r["mode"],r["shrink_lambda"]) for r in contrasts})],indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);main(p.parse_args().root)
