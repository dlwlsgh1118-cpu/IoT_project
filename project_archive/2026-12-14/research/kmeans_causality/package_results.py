"""Package reviewed outputs with the original two-level code layout preserved."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import zipfile
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;WS=HERE.parents[1]

def main(root,reviewed):
    if not reviewed:raise RuntimeError("Inspect the final rendered PDF before passing --visual-reviewed")
    pdf=WS/"output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf"
    text=WS/"output/FedMSE_KMeans_Causality_Research_20261130.txt"
    package=WS/"output/FedMSE_KMeans_Causality_Research_Package_20261130.zip"
    temporary=package.with_suffix(".zip.tmp");included=[]
    with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        def add(path,name):
            archive.write(path,name);included.append(dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for path in HERE.rglob("*"):
            synthetic_npz=path.suffix==".npz" and path.name in ["synthetic_frozen_demo.npz","overlap_rejection_demo.npz"]
            if path.is_file() and "__pycache__" not in path.parts and (path.suffix in [".py",".txt",".json",".csv"] or synthetic_npz):
                add(path,"research/kmeans_causality/"+str(path.relative_to(HERE)).replace("\\","/"))
        readme=(HERE/"READ_ME_FIRST.txt").read_text(encoding="utf-8")
        archive.writestr("READ_ME_FIRST.txt",readme)
        included.append(dict(path="READ_ME_FIRST.txt",sha256=hashlib.sha256(readme.encode("utf-8")).hexdigest()))
        for path in [pdf,text]:add(path,"report/"+path.name)
        figures=WS/"output/figures/kmeans_causality_20261130"
        if figures.exists():
            for path in sorted(figures.iterdir()):
                if path.suffix in [".png",".svg"]:add(path,"figures/"+path.name)
        for name in ["campaign_v1","external_rt_v1","head_followups_v1","whitening_control_v1","rotation_control_v1","covariance_prototype_v1"]:
            base=root/name
            for path in base.rglob("*"):
                if path.is_file() and path.suffix in [".json",".pt"] and "latents" not in path.parts and "source_snapshot" not in path.parts:
                    add(path,"experiments/"+name+"/"+str(path.relative_to(base)).replace("\\","/"))
        archive.writestr("package_manifest.json",json.dumps(included,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert "research/kmeans_causality/analyze.py" in archive.namelist()
        assert len(archive.namelist())==len(set(archive.namelist())),"Duplicate ZIP members"
    temporary.replace(package)
    previous={}
    status=root/"finalization_status.json"
    if status.exists():previous=json.loads(status.read_text(encoding="utf-8"))
    previous["campaign_state"]=json.loads((root/"campaign_v1/status.json").read_text(encoding="utf-8"))
    previous.update(state="complete_reviewed",visual_review_completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    pdf=str(pdf),pdf_pages=len(PdfReader(pdf).pages),package=str(package),files=len(included),
                    package_bytes=package.stat().st_size,package_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
                    code_layout="research/kmeans_causality preserved",package_crc_verified=True)
    status.write_text(json.dumps(previous,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:previous[k] for k in ["state","pdf_pages","package_bytes","package_sha256","files"]},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--visual-reviewed",action="store_true")
    a=p.parse_args();main(a.root,a.visual_reviewed)
