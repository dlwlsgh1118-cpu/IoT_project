"""Summarize completed, prespecified jobs without selecting a test winner."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def statistics(values):
    v=np.asarray(values,dtype=float)
    return dict(n=len(v),mean=float(v.mean()),sd=float(v.std(ddof=1)) if len(v)>1 else None,
                min=float(v.min()),max=float(v.max()),positive=int((v>0).sum()),negative=int((v<0).sum()))

def main(root):
    out=HERE/"results";out.mkdir(exist_ok=True)
    campaign=root/"campaign_v1";protocol=json.loads((campaign/"protocol_frozen.json").read_text(encoding="utf-8"))
    rows=[];completed=[]
    for job in protocol["jobs"]:
        folder=campaign/job["id"]
        if (folder/"complete.json").exists():
            completed.append(job)
            r=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
            assert len(r)==180 and len({(a["client"],a["method"],a["standardize"],a["k"]) for a in r})==180
            rows.extend(r)
    if not rows:
        print("No complete real-data job yet");return
    keys=list(rows[0])
    with (out/"real_all_client_metrics.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    contrasts=[];method_macros=[]
    for job in completed:
        group=[r for r in rows if r["job"]==job["id"]]
        def macro(method,std,k,metric="combined_auc"):
            return float(np.mean([r[metric] for r in group if r["method"]==method and r["standardize"]==std and r["k"]==k]))
        for method,std,k in sorted({(r["method"],r["standardize"],r["k"]) for r in group}):
            d={**job,"method":method,"standardize":std,"k":k}
            for metric in ["combined_auc","test_old_auc","test_new_auc","combined_fpr_cal5","test_old_fpr_cal5","test_new_fpr_cal5","combined_tpr_cal5","combined_fpr_cal1","combined_tpr_cal1"]:
                d[metric]=macro(method,std,k,metric)
            method_macros.append(d)
        a=macro("kmeans",True,1);b=macro("kmeans",False,1)
        c=macro("kmeans",True,3);d=macro("kmeans",False,3)
        row={**job,"CEN_standardized_K1_auc":a,"raw_K1_auc":b,"standardized_K3_auc":c,"raw_K3_auc":d,
             "K_effect_raw":d-b,"K_effect_std":c-a,"metric_effect_K1":b-a,
             "branch_total_contrast":d-a,"interaction":(d-b)-(c-a)}
        assert np.isclose(row["K_effect_raw"]+row["metric_effect_K1"],row["branch_total_contrast"])
        contrasts.append(row)
    groups={}
    for job in completed:
        key=(job["domain"],job["semantics"],job["kind"],job["lambda"])
        groups.setdefault(key,[]).append(job["id"])
    summaries=[]
    for key,ids in groups.items():
        group=[r for r in contrasts if r["id"] in ids]
        s=dict(domain=key[0],semantics=key[1],kind=key[2],shrink_lambda=key[3],completed_jobs=ids)
        for metric in ["CEN_standardized_K1_auc","raw_K1_auc","standardized_K3_auc","raw_K3_auc","K_effect_raw","K_effect_std","metric_effect_K1","branch_total_contrast","interaction"]:
            s[metric]=statistics([r[metric] for r in group])
        summaries.append(s)
    result=dict(protocol_sha256=hashlib.sha256((campaign/"protocol_frozen.json").read_bytes()).hexdigest(),
                completed_jobs=len(completed),planned_jobs=len(protocol["jobs"]),client_metric_records=len(rows),
                group_summaries=summaries,job_contrasts=contrasts,method_macros=method_macros,
                caution="Repeated clients, splits and initializations are dependent. Counts of improved cells are descriptive, not independent statistical trials. All candidate comparisons remain exploratory on the final corpus.")
    (out/"real_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    for name,data in [("real_job_contrasts.csv",contrasts),("real_method_macros.csv",method_macros)]:
        with (out/name).open("w",newline="",encoding="utf-8-sig") as stream:
            w=csv.DictWriter(stream,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print(json.dumps({"completed":len(completed),"records":len(rows),"groups":[{k:v for k,v in s.items() if k in ["domain","semantics","kind","shrink_lambda","K_effect_raw","K_effect_std","branch_total_contrast"]} for s in summaries]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);main(p.parse_args().root)
