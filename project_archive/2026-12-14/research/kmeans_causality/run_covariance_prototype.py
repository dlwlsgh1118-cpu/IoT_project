"""Exploratory fixed-encoder development after metric/rotation diagnostics.

Freeze this file and the algorithm before any new outcome is evaluated.
Compare all 18 primary encoders. Full refitting under five fixed rotations is
tested on the same six prespecified reference encoders as earlier diagnostics.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import numpy as np
from analyze import auc
from covariance_prototype import CovariancePrototype

HERE = Path(__file__).resolve().parent
ROLES = ["train", "radius", "calibration", "test_old", "test_new", "attack"]
REFERENCE = {"job_00", "job_01", "job_02", "job_09", "job_10", "job_11"}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def statistics(scores):
    normal = np.r_[scores["test_old"], scores["test_new"]]
    q = float(np.quantile(scores["calibration"], .95))
    return dict(auc=auc(normal, scores["attack"]),
                old_fpr=float((scores["test_old"] > q).mean()),
                new_fpr=float((scores["test_new"] > q).mean()),
                tpr=float((scores["attack"] > q).mean()))


def main(root):
    out = root/"covariance_prototype_v1"
    protocol = json.loads((root/"campaign_v1/protocol_frozen.json").read_text(encoding="utf-8"))
    jobs = [j for j in protocol["jobs"] if j["domain"].startswith("noniid") and j["kind"] == "norm" and j["lambda"] == 10.]
    sources = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
               for name in ["covariance_prototype.py", "run_covariance_prototype.py", "analyze.py"]}
    plan = out/"plan_frozen.json"
    if plan.exists():
        assert json.loads(plan.read_text(encoding="utf-8"))["sources"] == sources
    else:
        save(plan, dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), sources=sources,
             hypothesis="Global covariance corrects axis dependence; prototypes approximate residual local structure; normal radii model unequal cluster spread.",
             status="Post-hoc exploratory development after main norm10 and rotation results. No new independent confirmation or test-selected winner.",
             jobs=[j["id"] for j in jobs], k=[1, 3], alpha=.1, radius_correction=[False, True], radius_prior=30,
             metric="Raw latent covariance, isotropic shrinkage; deliberately no diagonal pre-standardization.",
             rotation_reference=sorted(REFERENCE), rotations=5, rotation_seed=86742,
             selection="Retain every setting, including failures. Normal-only fit/radius/calibration; no attack-based tuning."))
    rng = np.random.default_rng(86742)
    rotations = []
    for _ in range(5):
        q, r = np.linalg.qr(rng.normal(size=(11, 11)))
        rotations.append(q*np.where(np.diag(r) < 0, -1., 1.))
    rows, invariance, cross_errors = [], [], []
    for job in jobs:
        folder = root/"campaign_v1"/job["id"]
        if not (folder/"complete.json").exists():
            raise RuntimeError("Primary encoders must already be complete")
        main_metrics = json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        for path in sorted((folder/"latents").glob("client_*.npz")):
            target = out/job["id"]/(path.stem+".json")
            if target.exists():
                result = json.loads(target.read_text(encoding="utf-8"))
            else:
                with np.load(path, allow_pickle=False) as arrays:
                    data = {key: arrays[key] for key in ROLES}
                client = int(path.stem.split("_")[-1])
                result = dict(rows=[], invariance=[], cross_errors=[])
                for k in [1, 3]:
                    for radius in [False, True]:
                        head = CovariancePrototype(k=k, alpha=.1, radius_correction=radius).fit(data["train"], data["radius"])
                        scores = {role: head.score(x) for role, x in data.items() if role != "train"}
                        record = dict(job=job["id"], semantics=job["semantics"], split=job["split"], seed=job["seed"],
                                      client=client, k=k, radius_correction=radius, **statistics(scores))
                        result["rows"].append(record)
                        if not radius:
                            white = json.loads((root/"whitening_control_v1"/job["id"]/(path.stem+".json")).read_text(encoding="utf-8"))
                            previous = next(r["auc"] for r in white if not r["standardize"] and r["k"] == k and r["covariance_shrinkage"] == .1)
                            error = abs(previous-record["auc"])
                            result["cross_errors"].append(error)
                            assert error < 2e-5
                        if job["id"] in REFERENCE:
                            # Refit the complete algorithm; do not simply rotate stored centers.
                            for rotation, q in enumerate(rotations):
                                rotated = {role: x@q for role, x in data.items()}
                                counter = CovariancePrototype(k=k, alpha=.1, radius_correction=radius).fit(rotated["train"], rotated["radius"])
                                checks = {role: counter.score(x) for role, x in rotated.items() if role != "train"}
                                error = max(float(np.abs(checks[role]-s).max()/max(1., np.abs(s).max())) for role, s in scores.items())
                                result["invariance"].append(dict(job=job["id"], client=client, k=k, radius_correction=radius,
                                    rotation=rotation, relative_score_error=error, auc_delta=statistics(checks)["auc"]-record["auc"]))
                                assert error < 1e-7, "Full refit failed orthogonal-coordinate invariance"
                save(target, result)
            rows.extend(result["rows"])
            invariance.extend(result["invariance"])
            cross_errors.extend(result["cross_errors"])
        save(out/"status.json", dict(state="evaluating", last_complete_job=job["id"], client_metric_records=len(rows)))
        print(json.dumps(dict(job=job["id"], client_metric_records=len(rows))), flush=True)
    macros = []
    for job in jobs:
        for k in [1, 3]:
            for radius in [False, True]:
                values = [r for r in rows if r["job"] == job["id"] and r["k"] == k and r["radius_correction"] == radius]
                assert len(values) == 10
                macros.append(dict(job=job["id"], k=k, radius_correction=radius,
                    **{key: float(np.mean([r[key] for r in values])) for key in ["auc", "old_fpr", "new_fpr", "tpr"]}))
    summary = []
    for k in [1, 3]:
        for radius in [False, True]:
            values = [r for r in macros if r["k"] == k and r["radius_correction"] == radius]
            summary.append(dict(k=k, radius_correction=radius, models=len(values),
                **{key: float(np.mean([r[key] for r in values])) for key in ["auc", "old_fpr", "new_fpr", "tpr"]}))
    output = dict(exploratory=True, models=len(jobs), records=len(rows), summary=summary, job_macros=macros, all_records=rows,
        full_refit_rotation_comparisons=len(invariance), max_relative_rotation_score_error=max(r["relative_score_error"] for r in invariance),
        max_abs_rotation_auc_delta=max(abs(r["auc_delta"]) for r in invariance),
        max_previous_whitening_auc_error=max(cross_errors), all_rotation_records=invariance,
        caveat="Coordinate invariance is an algebraic property, not AUC superiority, novelty or a distribution-shift false-alarm guarantee.")
    save(HERE/"results/covariance_prototype_summary.json", output)
    save(out/"status.json", dict(state="complete", models=len(jobs), records=len(rows), full_refit_rotation_comparisons=len(invariance)))
    print(json.dumps({k: v for k, v in output.items() if k not in ["job_macros", "all_records", "all_rotation_records"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root)
