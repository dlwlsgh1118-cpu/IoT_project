"""Summarize identical-function rotation diagnostics without selecting a model."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def summarize(root,quiet=False):
    base=root/"rotation_control_v1";records=[]
    for path in sorted(base.glob("job_*/client_*.json")):
        records.extend(dict(r,job=path.parent.name,client=path.stem) for r in json.loads(path.read_text(encoding="utf-8")))
    jobs=[job for job in sorted({r["job"] for r in records}) if len({r["client"] for r in records if r["job"]==job})==10]
    rows=[]
    for job in jobs:
        for k in [1,3]:
            data=[r for r in records if r["job"]==job and r["k"]==k]
            original=float(np.mean([r["standardized_auc"] for r in data if r["rotation"]==-1]))
            macro=[float(np.mean([r["standardized_auc"] for r in data if r["rotation"]==i])) for i in range(20)]
            rows.append(dict(job=job,k=k,original_std_auc=original,rotation_min=min(macro),rotation_max=max(macro),
                             rotation_range=max(macro)-min(macro),rotation_mean=float(np.mean(macro)),
                             raw_auc=float(np.mean([r["raw_K1_auc" if k==1 else "raw_K3_auc"] for r in data]))))
    table=[]
    for k in [1,3]:
        data=[r for r in rows if r["k"]==k]
        if data:table.append(dict(k=k,models=len(data),original_std_auc=float(np.mean([r["original_std_auc"] for r in data])),
                                  mean_rotation_min=float(np.mean([r["rotation_min"] for r in data])),
                                  mean_rotation_max=float(np.mean([r["rotation_max"] for r in data])),
                                  mean_rotation_range=float(np.mean([r["rotation_range"] for r in data]))))
    result=dict(completed_jobs=jobs,records=len(records),summary=table,model_ranges=rows,all_records=records,
                max_raw_distance_relative_error=max((r["raw_K3_distance_relative_error"] for r in records),default=None),
                caution="Rotations are diagnostics of equivalent SAE functions. Minima/maxima are not selected detector performance and all reuse the same test observations.")
    if (base/"plan_frozen.json").exists():result["plan"]=json.loads((base/"plan_frozen.json").read_text(encoding="utf-8"))
    (HERE/"results/rotation_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if not quiet:print(json.dumps({k:v for k,v in result.items() if k in ["completed_jobs","records","summary","max_raw_distance_relative_error"]},indent=2))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);summarize(p.parse_args().root)
