"""Finish the current experiment, never schedule a future automation.

Wait for the running campaign, aggregate all completed jobs, independently check
data/weights/metrics, build and render the memo, and package reviewable evidence.
Visual review is explicitly left for the assistant, not falsely auto-certified.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import subprocess
import time
import zipfile

HERE=Path(__file__).resolve().parent;WS=HERE.parents[1]
RUNTIME=Path(r"C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt\dependencies")
PY=RUNTIME/"python/python.exe"
TORCHPY=Path(r"C:\Users\dlwls\LocalProjects\fedmse\.venv\Scripts\python.exe")
POPPLER=RUNTIME/"native/poppler/Library/bin/pdftoppm.exe"

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8");tmp.replace(path)

def run(python,script,*args):
    subprocess.run([str(python),str(HERE/script),*map(str,args)],cwd=WS,check=True)

def main(root,hours):
    deadline=time.time()+hours*3600;status=root/"finalization_status.json"
    save(status,dict(state="waiting_for_current_experiment",started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    try:
        while time.time()<deadline:
            primary=json.loads((root/"campaign_v1/status.json").read_text(encoding="utf-8"))
            if primary["state"] in ["complete","budget_stopped","failed"]:break
            time.sleep(20)
        else:raise TimeoutError("Finalizer observation budget ended before training stopped")
        if primary["state"]=="failed":raise RuntimeError("Campaign failed; inspect its saved status and console log")
        for name in ["head_followups_v1","whitening_control_v1"]:
            while time.time()<deadline:
                state=json.loads((root/name/"status.json").read_text(encoding="utf-8"))
                if state["state"] in ["complete","budget_stopped"]:break
                time.sleep(20)
        save(status,dict(state="summarizing_and_verifying",campaign_state=primary))
        for script in ["summarize_real_campaign.py","summarize_external.py","summarize_followups.py"]:
            run(PY,script,"--root",root)
        run(TORCHPY,"verify_campaign.py","--root",root)
        run(PY,"build_report.py","--root",root)
        run(TORCHPY,"make_figures.py")
        pdf=WS/"output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf"
        qa=WS/"tmp/kmeans_report_final_qa";qa.mkdir(parents=True,exist_ok=True)
        subprocess.run([str(POPPLER),"-r","110","-png",str(pdf),str(qa/"page")],check=True)
        # Pillow is bundled alongside reportlab; render a compact contact sheet.
        code="""from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__import__('sys').argv[1]);ps=sorted(p.glob('page-*.png'));w,h=310,455
out=Image.new('RGB',(4*w,((len(ps)+3)//4)*h),'#dbe3ed');d=ImageDraw.Draw(out)
for i,page in enumerate(ps):
 im=Image.open(page).convert('RGB');im.thumbnail((w-12,h-25));x=(i%4)*w+6;y=(i//4)*h+20;out.paste(im,(x,y));d.text((x,y-16),str(i+1),fill='black')
out.save(p/'contact.png')
"""
        subprocess.run([str(PY),"-c",code,str(qa)],check=True)
        package=WS/"output/FedMSE_KMeans_Causality_Research_Package_20261130.zip"
        included=[]
        with zipfile.ZipFile(package,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            def add(path,name):
                archive.write(path,name);included.append(dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for file in HERE.rglob("*"):
                if file.is_file() and "__pycache__" not in file.parts and file.suffix in [".py",".txt",".json",".csv"]:
                    add(file,"research/kmeans_causality/"+str(file.relative_to(HERE)).replace("\\","/"))
            readme=(HERE/"READ_ME_FIRST.txt").read_text(encoding="utf-8")
            archive.writestr("READ_ME_FIRST.txt",readme)
            included.append(dict(path="READ_ME_FIRST.txt",sha256=hashlib.sha256(readme.encode("utf-8")).hexdigest()))
            for file in [pdf,WS/"output/FedMSE_KMeans_Causality_Research_20261130.txt"]:
                add(file,"report/"+file.name)
            figure_dir=WS/"output/figures/kmeans_causality_20261130"
            for file in sorted(figure_dir.iterdir()):
                if file.suffix in [".png",".svg"]:add(file,"figures/"+file.name)
            for folder_name in ["campaign_v1","external_rt_v1","head_followups_v1","whitening_control_v1","rotation_control_v1"]:
                base=root/folder_name
                for file in base.rglob("*"):
                    if file.is_file() and file.suffix in [".json",".pt"] and "latents" not in file.parts and "source_snapshot" not in file.parts:
                        add(file,"experiments/"+folder_name+"/"+str(file.relative_to(base)).replace("\\","/"))
            archive.writestr("package_manifest.json",json.dumps(included,ensure_ascii=False,indent=2))
        with zipfile.ZipFile(package) as archive:
            if archive.testzip() is not None:raise RuntimeError("Package CRC check failed")
        save(status,dict(state="awaiting_visual_review",completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             campaign_state=primary,pdf=str(pdf),package=str(package),package_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
             files=len(included),contact_sheet=str(qa/"contact.png")))
        print(json.dumps(dict(state="awaiting_visual_review",pdf=str(pdf),package=str(package)),ensure_ascii=False),flush=True)
    except BaseException as exc:
        save(status,dict(state="failed",error=repr(exc)));raise

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--hours",type=float,default=6.25)
    a=p.parse_args();main(a.root,a.hours)
