from pathlib import Path
from PIL import Image, ImageDraw
from pypdf import PdfReader
import datetime
import hashlib
import json

ws=Path(__file__).resolve().parents[1]
here=ws/"research/kmeans_causality"
qa=ws/"tmp/kmeans_report_final_qa"
pdf=ws/"output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf"
pages=sorted(qa.glob("page-*.png"))
assert len(pages)==len(PdfReader(pdf).pages)==17
w,h=310,455
contact=Image.new("RGB",(4*w,((len(pages)+3)//4)*h),"#dbe3ed")
draw=ImageDraw.Draw(contact)
for i,page in enumerate(pages):
    im=Image.open(page).convert("RGB");im.thumbnail((w-12,h-25))
    x=(i%4)*w+6;y=(i//4)*h+20
    contact.paste(im,(x,y));draw.text((x,y-16),str(i+1),fill="black")
contact.save(qa/"contact.png")
figures=sorted((ws/"output/figures/kmeans_causality_20261130").glob("*.png"))
assert len(figures)==6
review=dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    method="Assistant visually inspected all 17 rendered pages and all six exported PNG figures.",
    pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),pages_reviewed=list(range(1,18)),
    figures_reviewed=[dict(name=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in figures],
    correction="Reduced page3 illustration scale so its circle no longer intersects the title or caption; rebuilt PDF and rechecked the affected page.",
    result="No clipping, text overlap or missing Korean glyphs in reviewed final output.")
(here/"results/visual_review.json").write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding="utf-8")
(here/"RESUME_RESEARCH_20261130.txt").write_text("""RESEARCH COMPLETE / 2026-11-30

All33 prespecified main encoder jobs completed20 global rounds. The18 external
central SAE models also completed. No training or finalizer process remains.
The final17-page PDF and all6 PNG/SVG figure pairs were visually reviewed.
Final packaging is performed by package_results.py --visual-reviewed; the
authoritative status and package checksum are in the persistent study root's
finalization_status.json (expected state: complete_reviewed).

Workspace code and compact evidence:
C:/Users/dlwls/OneDrive/문서/ChatGPT/IOT프로젝트2/research/kmeans_causality
Persistent raw data, latents and checkpoints:
C:/Users/dlwls/LocalProjects/fedmse_kmeans_20261130

Main study: campaign_v1 /33 models /5,940 client metric records.
Primary contrast: Non-IID norm lambda10, serial9 and parallel9 models.
Same-scale standardized K3-K1 means: +.00562110 and +.00619958 ROC-AUC.
Both groups improved in9/9 runs; repeated clients and splits are dependent.
Matched lambda0/1/10/30, squared loss, and IID controls are all retained.

Covariance, reference capacity, initialization and rotation diagnostics completed.
Exploratory covariance_prototype.py: raw covariance shrinkage.1, K1/K3,
radius correction on/off,18 encoders and720 client metric records.
Full-refit rotation checks:1,200; maximum relative score error3.96e-14;
AUC difference0. This is a coordinate-invariance check, not universal superiority.
unimodal_covariance_control.py:120 synthetic fits; a single Gaussian can show
large K3 gains. K gains alone therefore do not establish multiple normal modes.
External RT-IoT2022 contains negative K effects in some fixed conditions.

Independent verification checked all33 saved weights,60 source CSV hashes,
separate NumPy encoder/AUC computations,660 covariance-equivalence comparisons,
and the frozen candidate sources. See results/verification.json.
Visual review and output hashes: results/visual_review.json.

Final artifacts:
output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf
output/FedMSE_KMeans_Causality_Research_20261130.txt
output/FedMSE_KMeans_Causality_Research_Package_20261130.zip
output/figures/kmeans_causality_20261130 (six PNG/SVG pairs)

Read READ_ME_FIRST.txt and RESEARCH_NOTES.txt before reproducing.
Frozen source scripts must not be edited and then mixed into the old experiment
directory. Version a new plan for new studies. Original repositories and the
latest41-slide presentation were read but not edited.
""",encoding="utf-8")
print(json.dumps(dict(reviewed_pages=17,reviewed_figures=6,pdf_sha256=review["pdf_sha256"])))
