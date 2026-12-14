"""Recalculate branch evidence and run explicitly synthetic causal interventions.

Only NumPy is required. Synthetic results are not N-BaIoT measurements.
The small NumPy Lloyd implementation is an inspectable mechanism demonstration,
not a bitwise reproduction of sklearn.cluster.KMeans.
"""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
CLIENTS = [f"NBa-Scen2-Client-{i}" for i in range(1, 11)]

def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read_run(tag, seed, agg):
    path = HERE / "evidence/runs" / f"{tag}_Run_{seed}_FL-IoT_0.5_hybrid_{agg}_results.json"
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            key, metrics = next(iter(d.items()))
            records.append((int(key.split("_")[-1]), metrics))
    assert [r for r, _ in records] == list(range(1, len(records)+1))
    return records

def audit_branch():
    seed_rows, client_rows, agg_rows = [], [], []
    detail = {}
    for agg in ["avg", "fedprox", "mse_avg"]:
        base_final, km_final, all_deltas = [], [], []
        trace_identical = True
        per_client = []
        for seed in range(5):
            base = read_run("Baseline", seed, agg)
            km = read_run("KMEANS3", seed, agg)
            same_trace = len(base) == len(km) and all(
                a[0] == b[0] and a[1]["global_loss"] == b[1]["global_loss"] and
                a[1]["join_clients"] == b[1]["join_clients"] for a, b in zip(base, km))
            trace_identical &= same_trace
            b = np.array([base[-1][1][c] for c in CLIENTS])
            k = np.array([km[-1][1][c] for c in CLIENTS])
            base_final.append(b.mean()); km_final.append(k.mean())
            per_client.append(k-b)
            best = []
            for records in [base, km]:
                eligible = records[4:] if len(records) >= 5 else records[-1:]
                best.append(max(float(np.mean([m[c] for c in CLIENTS])) for _, m in eligible))
            seed_rows.append(dict(aggregation=agg, run=seed, stopped_round=len(base),
                                  baseline_final=float(b.mean()), k3_final=float(k.mean()),
                                  delta=float((k-b).mean()), delta_auc_points=float((k-b).mean()*100),
                                  baseline_best_r5_fallback=best[0], k3_best_r5_fallback=best[1],
                                  same_training_trace=bool(same_trace)))
            for c, bv, kv in zip(CLIENTS, b, k):
                client_rows.append(dict(aggregation=agg, run=seed, client=c,
                                        baseline=float(bv), k3=float(kv), delta=float(kv-bv)))
            if len(base) == len(km):
                for (_, bm), (_, km_) in zip(base, km):
                    all_deltas.extend(km_[c]-bm[c] for c in CLIENTS)
        b, k, pc = np.array(base_final), np.array(km_final), np.array(per_client)
        row = dict(aggregation=agg, baseline_mean=float(b.mean()), baseline_sd_population=float(b.std()),
                   k3_mean=float(k.mean()), k3_sd_population=float(k.std()),
                   paired_gain_mean=float((k-b).mean()), paired_gain_sd_sample=float((k-b).std(ddof=1)),
                   improved_runs=int((k>b).sum()), same_training_trace=bool(trace_identical),
                   paired_round_client_cells=len(all_deltas), positive_cells=int((np.array(all_deltas)>0).sum()),
                   negative_cells=int((np.array(all_deltas)<0).sum()))
        agg_rows.append(row)
        detail[agg] = {"summary": row, "per_client_mean_delta": dict(zip(CLIENTS, pc.mean(0).tolist())),
                       "per_client_wins": dict(zip(CLIENTS, (pc>0).sum(0).tolist()))}
    write_csv("paired_runs.csv", seed_rows)
    write_csv("paired_clients.csv", client_rows)
    write_csv("aggregation_summary.csv", agg_rows)
    # The published summary uses population standard deviations (ddof=0).
    assert round(detail["mse_avg"]["summary"]["baseline_mean"], 4) == .9670
    assert round(detail["mse_avg"]["summary"]["k3_mean"], 4) == .9742
    return detail

def squared_distances(x, centers):
    return np.maximum(((x[:, None, :] - centers[None, :, :])**2).sum(2), 0)

def fit_kmeans(x, k, seed=42, n_init=10, max_iter=100):
    """k-means++ initialization followed by Lloyd updates; deterministic restarts."""
    x = np.asarray(x, dtype=np.float64)
    if k == 1:
        return x.mean(0, keepdims=True)
    best = None
    for restart in range(n_init):
        rng = np.random.default_rng(seed + restart*104729)
        centers = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d2 = squared_distances(x, np.array(centers)).min(1)
            idx = rng.choice(len(x), p=d2/d2.sum()) if d2.sum() > 0 else rng.integers(len(x))
            centers.append(x[idx])
        centers = np.array(centers)
        for _ in range(max_iter):
            d = squared_distances(x, centers)
            labels = d.argmin(1)
            updated = np.array([x[labels == j].mean(0) if np.any(labels == j)
                                else x[d.min(1).argmax()] for j in range(k)])
            if np.max(np.abs(updated-centers)) < 1e-8:
                centers = updated
                break
            centers = updated
        inertia = squared_distances(x, centers).min(1).sum()
        if best is None or inertia < best[0]:
            best = (inertia, centers.copy())
    return best[1]

def auc(normal, attack):
    """P(score_attack > score_normal) + .5 P(tie); sorted search implementation."""
    n = np.sort(normal)
    return float(np.mean((np.searchsorted(n, attack, side="left") +
                          np.searchsorted(n, attack, side="right")) / (2*len(n))))

def evaluate_arrays(train, cal, normal, attack, k, standardize, seed=42):
    assert train.ndim == 2 and len(train) >= k
    assert all(a.shape[1] == train.shape[1] and np.isfinite(a).all()
               for a in [train, cal, normal, attack])
    mu = train.mean(0)
    scale = train.std(0) if standardize else np.ones(train.shape[1])
    scale = np.where(scale == 0, 1, scale)
    transform = lambda x: (x-mu)/scale
    z = transform(train)
    centers = fit_kmeans(z, k, seed=seed)
    score = lambda x: np.sqrt(squared_distances(transform(x), centers).min(1))
    nc, nn, aa = score(cal), score(normal), score(attack)
    threshold = float(np.quantile(nc, .95))
    labels = squared_distances(z, centers).argmin(1)
    means = np.array([z[labels==i].mean(0) if np.any(labels==i) else centers[i] for i in range(k)])
    tss = float(((z-z.mean(0))**2).sum())
    wss = float(((z-means[labels])**2).sum())
    bss = float(sum((labels==i).sum()*((means[i]-z.mean(0))**2).sum() for i in range(k)))
    assert np.isclose(tss, wss+bss, rtol=1e-10, atol=1e-8), "Variance decomposition failed"
    return {"auc": auc(nn, aa), "fpr": float((nn>threshold).mean()),
            "tpr": float((aa>threshold).mean()), "threshold": threshold,
            "normal_mean_score": float(nn.mean()), "attack_mean_score": float(aa.mean()),
            "between_ratio": bss/tss if tss else 0., "wss_per_row": wss/len(z),
            "cluster_counts": [int((labels==i).sum()) for i in range(k)]}

def make_synthetic(seed, separation, attack_location="gap", anisotropic=False, n_train=600):
    rng = np.random.default_rng(seed)
    def normals(n):
        side = rng.choice([-1., 1.], size=n)
        x = rng.normal(0, .30, (n, 2))
        x[:, 0] += side*separation
        if anisotropic:
            x[:, 1] *= 25
        return x
    train, cal, test = normals(n_train), normals(500), normals(1200)
    if attack_location == "gap":
        attack = rng.normal(0, .18, (1200, 2))
        if anisotropic:
            attack[:, 1] = rng.normal(0, 7.5, len(attack))
    elif attack_location == "near_normal_modes":
        attack = normals(1200)
        attack[:, 1] += .7
    else:
        attack = rng.normal(0, .3, (1200, 2)) + [0, 4]
    return train, cal, test, attack

def synthetic_study():
    rows = []
    # Intervene on the spacing of normal modes, holding other generation rules fixed.
    for separation in [0., .5, 1., 2., 4.]:
        for seed in range(10):
            arrays = make_synthetic(seed, separation)
            for k in [1, 2, 3, 6]:
                r = evaluate_arrays(*arrays, k=k, standardize=False)
                rows.append(dict(study="mode_separation", separation=separation,
                                 seed=seed, k=k, standardize=False, **r))
    # Same coordinates: identify how scaling and K each affect score ranking.
    for seed in range(10):
        arrays = make_synthetic(seed, 2., anisotropic=True)
        for std in [False, True]:
            for k in [1, 3]:
                r = evaluate_arrays(*arrays, k=k, standardize=std)
                rows.append(dict(study="scaling_factorial", separation=2., seed=seed,
                                 k=k, standardize=std, **r))
    # Negative control: same unimodal normal distribution, far-away attacks.
    for seed in range(10):
        arrays = make_synthetic(seed, 0., attack_location="far")
        for k in [1, 2, 3, 6]:
            r = evaluate_arrays(*arrays, k=k, standardize=False)
            rows.append(dict(study="unimodal_far_attack", separation=0., seed=seed,
                             k=k, standardize=False, **r))
    write_csv("synthetic_interventions.csv", rows)
    groups = {}
    for row in rows:
        key = (row["study"], row["separation"], row["k"], row["standardize"])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, values in groups.items():
        row = dict(zip(["study", "separation", "k", "standardize"], key))
        for metric in ["auc", "fpr", "tpr", "between_ratio", "wss_per_row"]:
            data = np.array([v[metric] for v in values])
            row[metric+"_mean"] = float(data.mean())
            row[metric+"_sd"] = float(data.std(ddof=1))
        summary.append(row)
    write_csv("synthetic_summary.csv", summary)
    return summary

def sanity_checks():
    assert auc(np.array([0., 1]), np.array([2., 3])) == 1.
    assert auc(np.array([2., 3]), np.array([0., 1])) == 0.
    assert auc(np.array([1., 1]), np.array([1., 1])) == .5
    x = np.array([[-4., -.2], [-4., .2], [4., -.2], [4., .2]])
    assert np.allclose(fit_kmeans(x, 1), x.mean(0, keepdims=True))
    c = fit_kmeans(x, 2)
    assert np.allclose(np.sort(c[:, 0]), [-4., 4.])
    # Deliberate counterexample: an attack directly at a normal-mode mean.
    # K=2 accepts it more readily than normal observations offset from that mean.
    midpoint = np.array([[0., 0.]])
    on_mode = np.array([[4., 0.]])
    s1 = lambda a: np.sqrt(squared_distances(a, fit_kmeans(x, 1)).min(1))
    s2 = lambda a: np.sqrt(squared_distances(a, c).min(1))
    assert s1(midpoint)[0] < s1(x).min() and s2(midpoint)[0] > s2(x).max()
    assert s2(on_mode)[0] < s2(x).min()
    return {"auc_direction_and_ties": True, "k1_equals_sample_mean": True,
            "variance_decomposition": "asserted for every fit",
            "gap_attack_reversal": True, "attack_on_normal_mode_counterexample": True}

if __name__ == "__main__":
    checks = sanity_checks()
    evidence = audit_branch()
    synthetic = synthetic_study()
    result = {"branch": evidence, "synthetic": synthetic, "checks": checks,
              "synthetic_notice": "Controlled synthetic geometry only; not N-BaIoT replication.",
              "numpy_version": np.__version__}
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"branch": {k:v["summary"] for k,v in evidence.items()},
                      "synthetic_fits": 280, "checks": checks}, ensure_ascii=False, indent=2))
