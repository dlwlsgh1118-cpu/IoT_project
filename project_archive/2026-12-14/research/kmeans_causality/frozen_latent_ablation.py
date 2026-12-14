"""Factorial re-evaluation of a FROZEN encoder's latent arrays.

Input .npz keys: train_normal, calibration_normal, test_normal, test_attack.
Required ID keys (one per row): train_ids, calibration_ids,
test_normal_ids, test_attack_ids. IDs must be globally unique within this file.
Use one file per client / encoder seed / fixed checkpoint. Never select a file
or checkpoint using the test labels. The tested portable default is NumPy.
The optional sklearn backend uses the branch settings (random_state=42,
n_init=10) when that dependency is available. NumPy does not claim bitwise
identity with sklearn's initialization or stopping behavior.

Example:
  python frozen_latent_ablation.py --input client1_seed0.npz --output ablation.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze import auc, fit_kmeans, squared_distances

def run(path, output, backend="numpy", ks=(1, 2, 3, 4, 6, 8)):
    arrays = np.load(path, allow_pickle=False)
    keys = ["train_normal", "calibration_normal", "test_normal", "test_attack"]
    data = [np.asarray(arrays[k], dtype=np.float64) for k in keys]
    id_keys = ["train_ids", "calibration_ids", "test_normal_ids", "test_attack_ids"]
    ids = [np.asarray(arrays[k]).astype(str) for k in id_keys]
    if any(x.ndim != 2 or not len(x) or not np.isfinite(x).all() for x in data):
        raise ValueError("All latent arrays must be nonempty finite 2-D matrices")
    if any(x.shape[1] != data[0].shape[1] for x in data):
        raise ValueError("Latent dimensions differ")
    if any(x.ndim != 1 or len(x) != len(d) for x, d in zip(ids, data)):
        raise ValueError("Each ID array must match its latent rows")
    all_ids = np.concatenate(ids)
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Duplicate row IDs: training/calibration/test must be disjoint")
    if backend == "sklearn":
        from sklearn.cluster import KMeans
        import sklearn
        backend_version = sklearn.__version__
    else:
        backend_version = np.__version__
    train, calibration, normal, attack = data
    mean = train.mean(0)
    results = []
    for standardize in [False, True]:
        scale = train.std(0) if standardize else np.ones(train.shape[1])
        scale = np.where(scale == 0, 1., scale)
        z = [(x-mean)/scale for x in data]
        for k in ks:
            if k > len(train) or k > len(np.unique(z[0], axis=0)):
                continue
            if k == 1:
                centers = z[0].mean(0, keepdims=True)
            elif backend == "sklearn":
                centers = KMeans(n_clusters=k, random_state=42, n_init=10).fit(z[0]).cluster_centers_
            else:
                centers = fit_kmeans(z[0], k)
            scores = [np.sqrt(squared_distances(x, centers).min(1)) for x in z]
            threshold = float(np.quantile(scores[1], .95))
            labels = squared_distances(z[0], centers).argmin(1)
            tss = float(((z[0]-z[0].mean(0))**2).sum())
            wss = float(squared_distances(z[0], centers).min(1).sum())
            results.append({"k": k, "standardize": standardize,
                            "auc": auc(scores[2], scores[3]),
                            "threshold_95pct_normal_calibration": threshold,
                            "test_fpr": float((scores[2]>threshold).mean()),
                            "test_tpr": float((scores[3]>threshold).mean()),
                            "train_explained_distortion_ratio": 1-wss/tss if tss else 0.,
                            "cluster_counts": [int((labels==j).sum()) for j in range(k)]})
    lookup = {(r["standardize"], r["k"]): r for r in results}
    effects = {}
    if all(key in lookup for key in [(False, 1), (False, 3), (True, 1), (True, 3)]):
        a = lambda std, k: lookup[std, k]["auc"]
        effects = {"K_effect_raw": a(False,3)-a(False,1),
                   "K_effect_standardized": a(True,3)-a(True,1),
                   "scaling_effect_at_K1": a(False,1)-a(True,1),
                   "branch_total_change": a(False,3)-a(True,1),
                   "interaction": (a(False,3)-a(False,1))-(a(True,3)-a(True,1))}
        assert np.isclose(effects["branch_total_change"],
                          effects["K_effect_raw"]+effects["scaling_effect_at_K1"])
    report = {"input": str(path.resolve()), "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "backend": backend, "backend_version": backend_version,
              "notice": "No encoder training; no test-label-based K or checkpoint selection. Results for all K are exploratory.",
              "row_counts": dict(zip(keys, map(len, data))), "results": results, "effects": effects}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=["sklearn", "numpy"], default="numpy")
    args = parser.parse_args()
    result = run(args.input, args.output, args.backend)
    print(json.dumps({"backend": args.backend, "row_counts": result["row_counts"], "effects": result["effects"]}, indent=2))
