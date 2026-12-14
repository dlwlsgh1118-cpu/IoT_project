"""Read-only export of the K-means branch and cached presentation evidence."""
from pathlib import Path
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
REPO = Path(r"C:\Users\dlwls\LocalProjects\IoT_project2")
GIT = r"C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies\native\git\cmd\git.exe"
REF = "origin/exp-non-iid"
OUT = HERE / "evidence"
OUT.mkdir(parents=True, exist_ok=True)

def git(*args):
    return subprocess.check_output([GIT, "-C", str(REPO), *args])

paths = git("ls-tree", "-r", "--name-only", REF).decode().splitlines()
selected = [p for p in paths if
    p.startswith("FedMSE/Checkpoint/Summarized") or
    (p.startswith("FedMSE/Checkpoint/Results/") and p.endswith(".json")) or
    p in ["FedMSE/src/main.py", "FedMSE/src/Evaluator/evaluator.py",
          "FedMSE/src/Model/Centroid.py", "FedMSE/src/Model/Shrink_Autoencoder.py",
          "FedMSE/Checkpoint/summarize_results_ignore_transition.py",
          "FedMSE/src/Configuration/scen2-nba-iot-10clients.json"]]
manifest = {"repository": str(REPO), "ref": REF,
            "commit": git("rev-parse", REF).decode().strip(), "files": []}
for name in selected:
    data = git("show", f"{REF}:{name}")
    if "/Checkpoint/Results/" in name:
        parts = name.split("/")
        experiment = parts[5].split("IID-Update")[0].rstrip("_") or "Baseline"
        target = OUT / "runs" / f"{experiment}_{parts[6]}_{parts[-1]}"
    else:
        target = OUT / "branch" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    manifest["files"].append({"path": name, "export": str(target.relative_to(OUT)), "sha256": hashlib.sha256(data).hexdigest()})
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

raw = json.loads((WORKSPACE / "tmp/toc_script_review_20261122/raw-output.json").read_text(encoding="utf-8-sig"))
if "content" in raw:
    for block in raw["content"]:
        if block.get("type") == "text":
            try:
                raw = json.loads(block["text"])
                break
            except (ValueError, KeyError):
                pass

def find_slides(x):
    if isinstance(x, dict):
        if "slides" in x:
            return x
        for v in x.values():
            r = find_slides(v)
            if r:
                return r
    elif isinstance(x, list):
        for v in x:
            r = find_slides(v)
            if r:
                return r

def texts(x):
    if isinstance(x, dict):
        if "textRun" in x:
            yield x["textRun"].get("content", "")
        for k, v in x.items():
            if k != "textRun":
                yield from texts(v)
    elif isinstance(x, list):
        for v in x:
            yield from texts(v)

deck = find_slides(raw)
slide_data = [{"page": i+1, "id": s.get("objectId"),
               "text": "".join(texts(s.get("pageElements", [])))}
              for i, s in enumerate(deck["slides"])] if deck else []
(OUT / "presentation_text.json").write_text(json.dumps(slide_data, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"commit": manifest["commit"], "exported_files": len(selected), "slides": len(slide_data)}, ensure_ascii=False))
for s in slide_data:
    if any(w.lower() in s["text"].lower() for w in ["kmeans", "k-means", "다중", "0.977", "0.974"]):
        print(json.dumps(s, ensure_ascii=False))
