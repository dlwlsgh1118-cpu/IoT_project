"""Aggregate all saved capacity, initialization, geometry and whitening checks."""
from pathlib import Path
import argparse
import json
import numpy as np

HERE=Path(__file__).resolve().parent
def avg(rows,key):return float(np.mean([r[key] for r in rows]))

def main(root):
    output=HERE/"results";records=[];mechanism=[];initialization=[]
    for path in sorted((root/"head_followups_v1").glob("job_*/client_*.json")):
        obj=json.loads(path.read_text(encoding="utf-8"));job=path.parent.name;client=path.stem
        for key,dest in [("capacity",records),("mechanism",mechanism),("initialization",initialization)]:
            dest.extend(dict(r,job=job,client=client) for r in obj[key])
    if records:
        capacity=[]
        for n in [32,64,128,256,"full"]:
            row={"capacity":n}
            for k in [1,3,8]:
                # Equal weight per client and model, averaging reference draws first.
                by_client={}
                for r in records:
                    if r["capacity"]==n and r["k"]==k and r["standardize"]:
                        by_client.setdefault((r["job"],r["client"]),[]).append(r["auc"])
                row[f"K{k}_auc"]=float(np.mean([np.mean(v) for v in by_client.values()]))
            capacity.append(row)
        relative_errors=[abs(r["decomposition_error"])/max(1,r["tss"]) for r in mechanism]
        moment_vs_auc=sum((r["mean_squared_score_margin_change"]>0)!=(r["auc_K3"]>r["auc_K1"]) for r in mechanism)
        result=dict(completed_client_studies=len({(r["job"],r["client"]) for r in records}),
                    capacity_records=len(records),initialization_records=len(initialization),mechanism_records=len(mechanism),
                    max_relative_variance_identity_error=max(relative_errors),
                    moment_gain_and_auc_gain_sign_disagreements=moment_vs_auc,
                    mean_ari_vs_seed42=avg(initialization,"ari_vs_seed42"),
                    observed_ratio_exceeds_gaussian_null_max=sum(r["distortion_ratio"]>r["gaussian_null_ratio_max"] for r in mechanism),
                    capacity_table=capacity,mechanism=mechanism,
                    headline=f"분산 항등식의 최대 상대 오차는 {max(relative_errors):.2e}였다. 평균 제곱 점수 분리도와 AUC의 개선 부호가 다른 경우도 {moment_vs_auc}/{len(mechanism)}개로 확인해, 평균 분리도 개선을 AUC 보장으로 쓰지 않았다.",
                    caution="Repeated samples and clients are dependent; Gaussian diagnostics are not formal modality tests. Capacity table uses a fixed full-training metric scaler.")
        (output/"followup_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    whitening=[]
    protocol=json.loads((root/"campaign_v1/protocol_frozen.json").read_text(encoding="utf-8"))
    meta={j["id"]:j for j in protocol["jobs"]}
    for path in sorted((root/"whitening_control_v1").glob("job_*/client_*.json")):
        whitening.extend(dict(r,job=path.parent.name,client=path.stem,**{k:v for k,v in meta[path.parent.name].items() if k!="id"}) for r in json.loads(path.read_text(encoding="utf-8")))
    if whitening:
        # Whole completed client sets only; primary lambda10 Non-IID norm models.
        eligible={r["job"] for r in whitening if len({a["client"] for a in whitening if a["job"]==r["job"]})==10}
        primary=[r for r in whitening if r["job"] in eligible and r["domain"].startswith("noniid") and r["kind"]=="norm" and r["lambda"]==10.]
        summaries=[]
        for alpha in [.01,.1,1.]:
            one=[r for r in primary if r["standardize"] and r["covariance_shrinkage"]==alpha and r["k"]==1]
            three=[r for r in primary if r["standardize"] and r["covariance_shrinkage"]==alpha and r["k"]==3]
            if not one or not three:continue
            summaries.append(dict(alpha=alpha,K1_auc=avg(one,"auc"),K3_auc=avg(three,"auc"),K_effect=avg(three,"auc")-avg(one,"auc")))
        result=dict(completed_jobs=len(eligible),primary_jobs=len({r["job"] for r in primary}),records=len(whitening),primary_standardized=summaries,
                    max_K1_vs_direct_mahalanobis_auc_error=max(abs(r.get("auc_vs_direct_mahalanobis_error",0.)) for r in whitening),
                    notice="Added after seeing job00. Exploratory; no test-selected whitening parameter. All completed outcomes retained.",all_records=whitening)
        (output/"whitening_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(capacity_records=len(records),mechanism_records=len(mechanism),whitening_records=len(whitening)),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);main(p.parse_args().root)
