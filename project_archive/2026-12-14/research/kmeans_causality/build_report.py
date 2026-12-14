"""Build a Korean research memo from audited artifacts, with vector figures."""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse
import json
import math
import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Flowable
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;WS=HERE.parents[1];OUT=WS/"output/pdf"
INK=colors.HexColor("#17243b");BLUE=colors.HexColor("#2156ab");MUTED=colors.HexColor("#5b697d")
PALE=colors.HexColor("#edf3fb");GREEN=colors.HexColor("#0d745e");RED=colors.HexColor("#b94249")
pdfmetrics.registerFont(TTFont("Malgun",r"C:\Windows\Fonts\malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunBold",r"C:\Windows\Fonts\malgunbd.ttf"))
pdfmetrics.registerFont(TTFont("Consolas",r"C:\Windows\Fonts\consola.ttf"))
ST={
 "title":ParagraphStyle("title",fontName="MalgunBold",fontSize=27,leading=37,textColor=INK,spaceAfter=15,wordWrap="CJK"),
 "h":ParagraphStyle("h",fontName="MalgunBold",fontSize=18,leading=27,textColor=INK,spaceAfter=14,wordWrap="CJK"),
 "sub":ParagraphStyle("sub",fontName="MalgunBold",fontSize=11.2,leading=18,textColor=BLUE,spaceBefore=9,spaceAfter=6,wordWrap="CJK"),
 "body":ParagraphStyle("body",fontName="Malgun",fontSize=10.2,leading=16.4,textColor=INK,spaceAfter=10,wordWrap="CJK"),
 "small":ParagraphStyle("small",fontName="Malgun",fontSize=8.6,leading=13.7,textColor=MUTED,spaceAfter=8,wordWrap="CJK"),
 "cell":ParagraphStyle("cell",fontName="Malgun",fontSize=8.6,leading=12.8,textColor=INK,wordWrap="CJK"),
 "cellh":ParagraphStyle("cellh",fontName="MalgunBold",fontSize=8.6,leading=12.8,textColor=colors.white,wordWrap="CJK"),
 "formula":ParagraphStyle("formula",fontName="Consolas",fontSize=10.2,leading=16.2,textColor=INK,spaceAfter=11),
}
TEXT=[]
def p(text,style="body"):
    TEXT.append(text)
    return Paragraph(escape(text).replace("\n","<br/>"),ST[style])
def table(headers,rows,widths=None):
    TEXT.append(" | ".join(map(str,headers)))
    TEXT.extend(" | ".join(map(str,r)) for r in rows)
    cells=[[Paragraph(escape(str(c)),ST["cellh"]) for c in headers]]+[[Paragraph(escape(str(c)),ST["cell"]) for c in r] for r in rows]
    t=Table(cells,colWidths=widths or [499/len(headers)]*len(headers),repeatRows=1,hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),INK),("VALIGN",(0,0),(-1,-1),"TOP"),
                          ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
                          ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
                          ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,PALE]),
                          ("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#c9d5e5"))]))
    return t
def heading(number,title):
    return [p(f"RESEARCH NOTE  /  {number:02d}","small"),p(title,"h")]
def section(story,number,title):
    if story:story.append(PageBreak())
    story.extend(heading(number,title))
def f(v,n=4):return f"{v:.{n}f}"
def points(v):return f"{100*v:+.3f}"
def mean(rows,key):return float(np.mean([r[key] for r in rows]))

class Geometry(Flowable):
    def __init__(self):super().__init__();self.width=499;self.height=215
    def draw(self):
        c=self.canv;rng=np.random.default_rng(7)
        normal=np.r_[rng.normal([-2,0],[.22,.25],(30,2)),rng.normal([2,0],[.22,.25],(30,2))]
        attack=rng.normal([0,0],[.12,.18],(10,2))
        for panel in [0,1]:
            ox=122+panel*254;oy=107;scale=27
            c.setFillColor(PALE);c.roundRect(panel*254,15,245,190,8,fill=1,stroke=0)
            c.setFont("MalgunBold",10);c.setFillColor(INK)
            c.drawCentredString(ox,185,"단일 중심점" if panel==0 else "다중 중심점 (설명용 K=2)")
            c.setStrokeColor(colors.HexColor("#84a4d6"));c.setLineWidth(1.2)
            if panel==0:c.circle(ox,oy,2.48*scale,stroke=1,fill=0)
            else:
                for x in [-2,2]:c.circle(ox+x*scale,oy,.78*scale,stroke=1,fill=0)
            for x,y in normal:
                c.setFillColor(BLUE);c.circle(ox+x*scale,oy+y*scale,2,fill=1,stroke=0)
            for x,y in attack:
                xx=ox+x*scale;yy=oy+y*scale;c.setStrokeColor(RED);c.setLineWidth(1)
                c.line(xx-2,yy-2,xx+2,yy+2);c.line(xx-2,yy+2,xx+2,yy-2)
            c.setFillColor(GREEN)
            for x in ([0] if panel==0 else [-2,2]):c.rect(ox+x*scale-3,oy-3,6,6,fill=1,stroke=0)
            c.setFont("Malgun",8);c.setFillColor(MUTED)
            c.drawCentredString(ox,28,"가운데 공격이 평균과 가깝다" if panel==0 else "가운데 공간을 정상 영역에서 제외")
        c.setFont("Malgun",8);c.setFillColor(MUTED);c.drawString(0,0,"파랑: 정상  /  빨강: 공격  /  초록: 중심점. 실제 N-BaIoT 투영도가 아닌 기하 설명이다.")

class KCurve(Flowable):
    def __init__(self,rows,ids):super().__init__();self.rows=[r for r in rows if r["id"] in ids and r["method"]=="kmeans"];self.width=499;self.height=180
    def draw(self):
        if not self.rows:return
        c=self.canv;ks=[1,2,3,4,6,8]
        values={s:[mean([r for r in self.rows if r["standardize"]==s and r["k"]==k],"combined_auc") for k in ks] for s in [False,True]}
        low=min(min(x) for x in values.values())-.0015;high=max(max(x) for x in values.values())+.0015
        if high-low<.004:high=low+.004
        left,bottom,w,h=43,30,440,125
        c.setStrokeColor(colors.HexColor("#c5d2e1"));c.line(left,bottom,left+w,bottom);c.line(left,bottom,left,bottom+h)
        c.setFont("Malgun",8);c.setFillColor(MUTED)
        for i in range(5):
            y=bottom+h*i/4;c.setStrokeColor(PALE);c.line(left,y,left+w,y)
            c.drawRightString(left-6,y-3,f"{low+(high-low)*i/4:.3f}")
        for j,k in enumerate(ks):c.drawCentredString(left+w*j/5,bottom-14,str(k))
        for std,col,label in [(False,BLUE,"raw latent"),(True,GREEN,"standardized latent")]:
            c.setStrokeColor(col);c.setFillColor(col);c.setLineWidth(1.6);prev=None
            for j,value in enumerate(values[std]):
                x=left+w*j/5;y=bottom+(value-low)/(high-low)*h
                if prev:c.line(*prev,x,y)
                c.circle(x,y,2.3,fill=1,stroke=0);prev=(x,y)
            c.setFont("Malgun",8);c.drawString(55 if not std else 220,166,label)
        c.setFillColor(MUTED);c.drawRightString(493,0,"K (고정 인코더, 완료된 주 비교의 macro AUC)")

def build(root,draft=False):
    from analyze_latent_geometry import analyze
    geometry=analyze(root,quiet=True)
    from summarize_rotation import summarize
    rotation=summarize(root,quiet=True)
    results=HERE/"results";audit=json.loads((results/"analysis.json").read_text(encoding="utf-8"))
    real=json.loads((results/"real_summary.json").read_text(encoding="utf-8")) if (results/"real_summary.json").exists() else None
    ext=json.loads((results/"external_summary.json").read_text(encoding="utf-8")) if (results/"external_summary.json").exists() else None
    extra=json.loads((results/"followup_summary.json").read_text(encoding="utf-8")) if (results/"followup_summary.json").exists() else None
    white=json.loads((results/"whitening_summary.json").read_text(encoding="utf-8")) if (results/"whitening_summary.json").exists() else None
    completed=real["completed_jobs"] if real else 0
    story=[]
    story.extend([p("FedMSE\n중심점을 늘리면\n왜 성능이 달라지는가","title"),p("가설, 코드 감사, 수학적 관계와 고정 인코더 통제 실험","sub"),
                  p("2026-11-30  |  원 브랜치 exp-non-iid / faef4d6  |  연구 메모"+("  |  중간 검토본" if draft else ""),"small")])
    story.append(p("핵심 가설은 정상 행동을 한 평균으로 표현하는 데서 생긴 기하적 오차가 다중 중심점으로 줄어든다는 것이다. 다만 정상 분포가 여러 모드라는 설명과, 한 분포의 방향별 퍼짐·상관관계를 더 잘 근사했다는 설명을 구분해야 한다."))
    if real and white:
        g=[a for a in real["group_summaries"] if a["domain"].startswith("noniid") and a["kind"]=="norm" and a["shrink_lambda"]==10]
        facts=" / ".join(f"{a['semantics']} {points(a['K_effect_std']['mean'])}" for a in g)
        w=white.get("primary_standardized",[])
        if w:
            one=next((a for a in w if a["alpha"]==1),None);small=next((a for a in w if a["alpha"]==.01),None)
            suffix=f" 공분산 보정 비교에서는 K의 추가 효과가 {points(one['K_effect'])}에서 {points(small['K_effect'])}포인트로 바뀌었다." if one and small else ""
            story.append(p("완료 범위의 핵심 결과: 같은 표준화 척도에서 K3-K1은 "+facts+" AUC 포인트였다."+suffix+" 다중 중심점의 효과와 정상 다봉성이라는 원인 해석은 구분해야 한다.","sub"))
    story.append(table(["근거","확인한 범위"],[
        ["기존 결과","5시드 MSEAvg 최종 AUC 0.9670 -> 0.9742. 중심점 수와 잠재 표준화가 동시에 변경됨."],
        ["이번 실제 데이터 비교",f"사전 지정 33개 중 {completed}개 완료. 각 고정 인코더에서 척도와 K를 분리. 완료 범위만 집계."],
        ["외부 보조 자료",f"RT-IoT2022 중앙 SAE {ext['completed_models'] if ext else 0}개. 연합학습 재현이나 미사용 확증 자료로 주장하지 않음."],
        ["수학과 반례","TSS=WSS+BSS, 점수 순서 변화, 척도 불변성. 정상 적합 감소가 AUC 향상을 보장하지 않음."]],[105,394]))
    story.append(Spacer(1,13));story.append(p("이 연구에서 주장할 것","sub"))
    story.append(p("“다중 중심점이 언제 유리한지”를 설명하고 검증한다. “K-means라는 새 알고리즘을 만들었다”, “정상 거리를 줄였으니 공격도 잘 찾는다”, “중심점 세 개가 항상 최적이다”라는 주장은 이 근거에서 나오지 않는다."))

    section(story,1,"코드가 실제로 바꾼 두 요인")
    story.append(p("CEN은 정상 잠재벡터에 StandardScaler를 적합한 뒤 영벡터까지의 거리를 잰다. K-means 분기는 표준화하지 않은 정상 잠재벡터에 K=3을 적합하고 최근접 중심점 거리를 사용한다. 원래 비교는 아래 표의 대각선 두 칸이다. [1,4]"))
    story.append(table(["잠재공간 거리 척도","K=1","K=3"],[["차원별 표준화","원래 CEN","중심점 수만 바꾸는 통제군"],["표준화 없음 (raw)","척도만 바꾸는 통제군","기존 KMEANS3"]],[155,172,172]))
    story.append(Spacer(1,13));story.append(p("s_CEN(z) = ||D^(-1)(z-mu)||_2\ns_K(z)   = min_k ||z-c_k||_2","formula"))
    story.append(p("입력 115차원에 대한 전처리와 잠재 11차원에 대한 표준화는 다른 단계다. raw latent는 입력 CSV의 전처리를 없앴다는 뜻이 아니다. K-means는 각 클라이언트의 로컬 정상 잠재벡터에 따로 적합된다. K=3은 기기 세 개나 서버 세 개를 뜻하지 않는다."))
    story.append(p("전체 변화의 정확한 분해","sub"))
    story.append(p("AUC(raw,K3)-AUC(std,K1)\n = [AUC(raw,K3)-AUC(raw,K1)]\n + [AUC(raw,K1)-AUC(std,K1)]","formula"))
    story.append(p("첫 괄호는 같은 raw 척도에서의 K 효과이고, 둘째는 K=1에서의 척도 효과다. std에서의 K 효과도 별도로 구하면 상호작용을 확인할 수 있다. 이는 점수 변환의 인과를 분리하는 통제이며 새로운 환경에서의 일반화를 자동으로 증명하지 않는다."))
    story.append(p("확인 위치: Centroid.py 16~33행, evaluator.py 25~35행. 현재 main.py 기본값은 K-means와 Dynamic Lambda가 모두 켜져 있으므로, 기본 실행 결과를 K-means 단독 결과로 부르면 안 된다.","small"))

    section(story,2,"왜 정상 군집 사이의 공간이 문제인가")
    story.append(Geometry());story.append(Spacer(1,13))
    story.append(p("정상이 -2와 +2 부근에 있고 공격은 가운데 0 부근에 있다고 하자. 전체 평균은 0이므로 단일 중심점은 공격을 가장 정상처럼 볼 수 있다. 두 정상 중심점까지의 최소 거리는 이 가운데 빈 공간을 이상으로 판정할 수 있다. 반대로 공격이 정상 모드 자체에 놓이면 이 방법도 구분하지 못한다."))
    story.append(p("핵심 분해: 전체 퍼짐 = 내부 퍼짐 + 군집 사이의 퍼짐","sub"))
    story.append(p("sum_i ||z_i-c||^2\n = sum_k sum_(i in C_k) ||z_i-c_k||^2\n + sum_k n_k ||c_k-c||^2\nTSS = WSS + BSS","formula"))
    story.append(p("z_i-c=(z_i-c_k)+(c_k-c)를 전개하면 군집 내부 잔차의 합이 0이므로 교차항이 사라진다. 단일 중심점의 정상 거리는 BSS까지 포함하지만, 군집별 중심은 그 간격을 분리한다. K-means가 최소화하는 것은 WSS다. 코드의 L2 거리를 제곱해도 비음수 점수의 순서는 같아 AUC는 변하지 않는다. [4]"))
    story.append(p("여기서 필요한 가정은 로컬 정상의 구조가 실제 잠재공간에 남아 있다는 것이다. 클라이언트 사이의 Non-IID만으로 로컬 내부에 여러 정상 모드가 있다고 결론내릴 수는 없다."))

    section(story,3,"수학적 연결과 성능 향상의 조건")
    story.append(p("정상이 성분 평균 mu_k, 공분산 Sigma_k, 비율 pi_k의 혼합이라면 다음 관계가 성립한다. 성분들이 잘 분리되고 추정이 정확할 때, 최근접 중심점은 군집 내부의 변동을 주로 반영한다."))
    story.append(p("c = sum_k pi_k*mu_k\nE||Z-c||^2\n = sum_k pi_k*tr(Sigma_k)\n + sum_k pi_k*||mu_k-c||^2","formula"))
    story.append(p("두 정상 모드 간 거리가 Delta이고 소수 모드의 비율이 p이면, 소수 모드 평균에서 전체 평균까지 거리는 (1-p)Delta다. 정상의 희소성이 큰 점수의 원인이 될 수 있다. 다만 표본이 부족하면 K-means가 그 소수 모드에 중심점을 할당하지 못할 수도 있다."))
    story.append(p("정상 거리만 줄이면 충분한가?","sub"))
    story.append(p("M_K = E_A[s_K(A)^2] - E_N[s_K(N)^2]\nM_K-M_1\n = E_N[s_1^2-s_K^2] - E_A[s_1^2-s_K^2]","formula"))
    story.append(p("정상 거리 감소와 공격 거리 감소를 함께 측정해야 한다. 공격이 정상 군집 사이에 있으면 오히려 공격 점수가 커질 수 있어 유리하다. 공격이 정상 중심점에 붙으면 공격 점수도 줄어 탐지가 나빠질 수 있다. 이 식은 평균 분리도의 정확한 관계이며 AUC 보장은 아니다."))
    story.append(p("AUC는 공격 점수가 정상 점수보다 큰 표본 쌍의 비율에 동점의 절반을 더한 값이다. 실제 AUC 향상은 교정한 순서 오류가 새로 만든 오류보다 많았는지로 확인한다. WSS 감소나 보기 좋은 2D 그림만으로는 부족하다."))
    story.append(p("설명용 충분조건","sub"))
    story.append(p("균형인 정상이 중심 ±a, 반지름 r인 두 공 안에 있어 전체 평균이 0이고, 공격은 원점 중심 반지름 b의 공 안에 있다고 하자. 중심점 추정 오차가 e 이하면 정상 거리는 r+e 이하, 공격 거리는 a-b-e 이상이다. 따라서 a > r+b+2e이면 다중 중심점은 모든 쌍의 순서를 바로잡는다. 단일 원점 중심은 a > r+b에서 그 순서를 반대로 본다. 이는 유계 기하의 충분조건이며 실제 자료 전체에 대한 보장은 아니다."))
    story.append(p("공통 구형 공분산의 Gaussian 혼합에서는 최소 중심점 거리가 음의 로그 밀도의 지배 성분 근사와 연결된다. 군집 크기·분산·밀도가 다르면 군집별 반지름, 공분산 거리, GMM을 비교할 논리적 이유가 생긴다. DAGMM 및 다중 구 SVDD와 개념적 연결이 있으나 학습 목적은 다르다. [2,3]"))

    section(story,4,"수축이 강해졌다는 설명만으로 부족한 이유")
    story.append(p("잠재벡터 전체가 같은 양수 a배가 되면 raw 거리와 정상 보정 임계값이 함께 a배가 된다. 점수 순서는 같으므로 AUC도 같다. 정상 분산이 양수인 차원의 표준화 역시 아래처럼 이 변화에 불변이다. 상수 차원의 예외 처리는 따로 고정해야 한다."))
    story.append(p("z' = a*z,  mu' = a*mu,  sigma' = a*sigma\n(z'-mu')/sigma' = (z-mu)/sigma","formula"))
    story.append(p("따라서 “정상을 작게 수축했으므로 AUC가 증가했다”는 설명은 충분하지 않다. 중요한 것은 상대적인 방향, 모드 구조, 정상과 공격의 순서다. 수축으로 식별 정보 자체가 사라졌다면 중심점만 늘려 복원할 수 없다."))
    story.append(p("다봉성과 비구형 분포를 구분한다","sub"))
    story.append(p("CEN의 차원별 표준화는 방향별 분산을 맞추지만 차원 사이의 상관관계까지 제거하지 않는다. 여러 중심점은 타원형의 단일 분포를 근사하는 데도 쓰일 수 있다. 공분산을 고려한 단일 중심점과 비교하면, 개선을 반드시 다봉성 때문이라고 설명해도 되는지 확인할 수 있다."))
    story.append(p("rho=BSS/TSS가 크다는 것만으로 여러 정상 모드가 입증되지 않는다. 하나의 Gaussian도 K-means로 나누면 rho가 커진다. 군집 안정성, 같은 공분산 Gaussian의 분할 정도, 정상 행동 메타데이터와 공격 점수 변화가 함께 필요하다."))
    story.append(p("원논문의 Eq.4는 잠재벡터의 제곱 L2를 쓰지만 공개 코드는 평균 L2 norm을 쓴다. 이번 후속 연구에서는 두 손실과 lambda를 별도 요인으로 표시했다. 손실·집계·K를 한 번에 바꾸고 개선을 한 원인에 돌리지 않는다. [1]"))
    story.append(p("복원 항도 원문은 표본 평균의 제곱 L2 합이고, 코드 MSELoss(mean)는 특징까지 평균한다. 제곱 수축 변형을 같은 원문 목적함수에 비례하도록 맞추려면 lambda_code=lambda_paper/D다. 이번 squared/lambda10은 코드의 복원 정규화를 유지한 수축 형태 통제이며 원문 lambda10의 직접 재현으로 부르지 않는다.","small"))

    section(story,5,"기존 발표 수치를 원시 기록으로 검산")
    branch=audit["branch"];rows=[]
    for agg,label in [("avg","FedAvg"),("fedprox","FedProx"),("mse_avg","MSEAvg")]:
        s=branch[agg]["summary"];rows.append([label,f(s["baseline_mean"]),f(s["k3_mean"]),points(s["paired_gain_mean"]),f"{s['improved_runs']}/5"])
    story.append(table(["집계","CEN AUC","KMEANS3 AUC","차이 (AUC 포인트)","개선 시드"],rows,[85,95,110,125,84]))
    story.append(Spacer(1,13));story.append(p("MSEAvg 시드별 차이는 +0.01078, +0.00591, +0.00092, +0.01321, +0.00517이다. 라운드별 전역 손실과 참여 클라이언트 목록이 일치해 탐지층 변경이 유력한 설명이다. 다만 파라미터 해시의 일치까지 검증한 것은 아니며, 중심점 수와 표준화 효과는 이 표에서 분리되지 않는다."))
    story.append(p("평균 향상을 모든 클라이언트의 향상으로 읽으면 안 된다. MSEAvg의 전체 라운드-클라이언트 570칸 중 407칸 개선, 157칸 악화, 6칸 동일이었다. Client-1과 Client-3의 최종 평균은 소폭 악화했다. 이 칸들은 서로 독립된 실험이 아니다."))
    story.append(p("발표에서 구분할 지표 해석","sub"))
    story.append(table(["원래 표현 / 수치","정확한 해석"],[
        ["Client-10: 0.9136 -> 0.9397","최종 AUC 약 +2.61 포인트. 약 +2.86%의 상대 증가와 구분."],
        ["브랜치 Best AUC: 0.9259 -> 0.9549","약 +2.90 AUC 포인트. 특정 임계값의 TPR 향상 수치가 아님."],
        ["KMEANS3와 DynLam 결합","0.9742는 K-means 단독, 결합은 0.9637. 최신 발표자료도 두 결과를 구분."],
        ["Best AUC R5+ / 수렴 최고","시험 AUC 최대 라운드 선택과 R3 종료 시드 대체를 포함. 수렴의 증명이 아님."]],[225,274]))
    story.append(Spacer(1,9));story.append(p("연결된 최신 Google Slides를 2026-11-30에 다시 읽었다. 현재 41장 중 관련 32~33쪽을 대조했다. 최종 수정은 2026-11-23 01:57 KST이며 revisionId는 근거 JSON에 보관했다. 이전 48장 편집본과 구분하고 원본 자료는 수정하지 않았다. [8]","small"))

    section(story,6,"합성 개입으로 재현한 장점과 반례")
    synth=audit["synthetic"]
    def syn(study,sep,k,std=False):return next(r for r in synth if r["study"]==study and r["separation"]==sep and r["k"]==k and r["standardize"]==std)
    story.append(p("정상 두 무리의 평균을 (-a,0), (+a,0)로 두고 군집 내부 표준편차는 0.30으로 고정했다. 공격은 가운데에서 생성했다. 정상 간격만 바꾸는 통제이며 실제 N-BaIoT 성능이 아니다. 독립 정상 보정으로 임계값을 정했고 10개 생성 시드, 총 280개 적합을 수행했다."))
    story.append(table(["정상 평균의 a","K1 AUC","K2 AUC","K3 AUC"],[[a,f(syn("mode_separation",a,1)["auc_mean"]),f(syn("mode_separation",a,2)["auc_mean"]),f(syn("mode_separation",a,3)["auc_mean"])] for a in [.5,1.,2.]],[124,125,125,125]))
    story.append(Spacer(1,13));story.append(p("분리된 정상 군집의 가운데에 공격이 있으면 단일 평균의 순서가 뒤집힌다. a=0.5에서는 K2가 K3보다 좋았고, a=1에서도 K2가 K3보다 좋았다. K를 계속 늘려 학습 WSS를 줄이는 것이 최적 탐지와 같지 않다."))
    story.append(p("척도도 결과를 뒤집는다","sub"))
    story.append(table(["같은 이방성 자료","K1 AUC","K3 AUC"],[["raw",f(syn("scaling_factorial",2.,1,False)["auc_mean"]),f(syn("scaling_factorial",2.,3,False)["auc_mean"])],["표준화",f(syn("scaling_factorial",2.,1,True)["auc_mean"]),f(syn("scaling_factorial",2.,3,True)["auc_mean"])]] ,[249,125,125]))
    story.append(Spacer(1,13));story.append(p("분산이 큰 무관 방향이 있으면 raw K3는 raw K1보다 악화했다. 표준화 후의 결과는 반대였다. 또 단봉 정상과 멀리 떨어진 공격의 음성 대조에서는 K1/2/3/6이 모두 AUC=1로 추가 이득이 없었다. 정상이 있는 위치의 공격은 다중 중심점도 놓치는 결정적 반례로 직접 검사했다."))

    section(story,7,"실제 데이터에서 원인을 나눈 실험")
    story.append(p(f"사전 지정 {33}개 중 {completed}개 인코더 학습이 완료된 범위를 집계했다. 원래 prepared Non-IID-10와 IID-10 자료를 원프로젝트에 보관된 분할 ZIP에서 추출하고 CRC 및 CSV 해시를 보관했다. 원 저장소의 코드는 수정하지 않았다."))
    story.append(table(["고정한 조건","목적"],[
        ["전역 정확 특징 해시로 역할 분할","같은 정상 특징이 다른 클라이언트의 학습/검증/시험에 중복 배치되는 누출 방지."],
        ["40/10/20/10/10/10%","학습 / 정상 검증 / 서버 개발 / 반지름 / 임계값 / 기존 정상 시험."],
        ["고정 최종 20라운드","시험 AUC로 라운드나 종료 시점을 선택하지 않음. 로컬은 최대100epoch, 정상 검증 patience3."],
        ["원 공개 코드의 순차 전달과 병렬 전달 분리","학습 의미가 다른 인코더를 섞어 비교하지 않음."],
        ["raw/std x K1/2/3/4/6/8","동일 인코더·자료·척도에서 중심점 개수의 효과 확인."],
        ["정상 q95/q99 임계값","AUC와 함께 기존/신규 정상 FPR, 공격 TPR을 보고." ]],[185,314]))
    story.append(Spacer(1,11));story.append(p("정상 참조는 학습 정상으로 적합하지만 임계값은 분리한 정상 자료로 정한다. 신규 정상 파일 중 비시험 정상 역할과 정확히 같은 특징을 가진 행은 제외한다. 시험 공격은 SAE 학습·표준화·K-means 적합·임계값 보정에 사용하지 않는다."))
    story.append(p("정확한 특징 중복은 통제했지만 시간 순서·플로 단위의 근접 중복까지 분리한 자료는 아니다. 가상 클라이언트의 반복 분할을 독립된 물리 기기나 새 시간대의 외부 검증으로 읽으면 안 된다.","small"))
    story.append(p("parallel은 각 로컬 모델이 같은 전역 가중치에서 출발한다는 의미이며 하드웨어 동시 실행은 아니다. 원 브랜치의 DynLam 스위치는 이 모델 복사도 함께 바꾼다. 날짜 형태의 분할 시드 숫자도 실제 수집일을 뜻하지 않는다.","small"))
    if geometry.get("max_abs_standardized_validation",0)>1e5:
        story.append(p(f"입력 진단에서 표준화한 정상 검증 값의 최대 절댓값이 {geometry['max_abs_standardized_validation']:.2e}였다. 일부 분할의 큰 검증 손실을 숨기지 않았다. 평균 제곱량은 이런 극단값에 민감하지만 AUC는 표본 쌍의 순서를 센다는 차이도 고려해야 한다.","small"))
    story.append(p("원래 팀 수치의 완전한 재생은 아니다. 새 해시 분할, 별도 정상 보정, 고정 라운드와 명시된 학습 의미를 사용한 통제 연구다. SciPy의 설치 DLL을 쓸 수 없어 NumPy의 공개된 Lloyd/k-means++ 구현을 사용했다. 동일 WSS 목적과 재시작 수를 쓰지만 sklearn과 비트 단위 결과 일치를 주장하지 않는다.","small"))

    section(story,8,"실제 고정 인코더의 2 x 2 결과")
    if real:
        main_groups=[g for g in real["group_summaries"] if g["domain"].startswith("noniid") and g["kind"]=="norm" and g["shrink_lambda"]==10]
        rows=[]
        for g in main_groups:
            rows.append([g["semantics"],g["raw_K1_auc"]["n"],f(g["CEN_standardized_K1_auc"]["mean"]),f(g["raw_K1_auc"]["mean"]),f(g["standardized_K3_auc"]["mean"]),f(g["raw_K3_auc"]["mean"])])
        story.append(table(["학습 의미","모델 수","std K1","raw K1","std K3","raw K3"],rows,[104,55,85,85,85,85]))
        story.append(Spacer(1,13))
        rows=[]
        for g in main_groups:
            rows.append([g["semantics"],points(g["K_effect_raw"]["mean"]),points(g["K_effect_std"]["mean"]),points(g["metric_effect_K1"]["mean"]),f"{g['K_effect_std']['positive']}/{g['K_effect_std']['n']}"])
        story.append(table(["학습 의미","K 효과 raw","K 효과 std","척도 효과 K1","std K 개선 모델"],rows,[104,95,95,110,95]))
        story.append(p("효과의 단위는 AUC 포인트다. 실행 시드는 초기화와 참여 클라이언트 선택을 함께 바꾼다. 반복 모델은 같은 원자료와 클라이언트를 공유하므로 개선 모델 개수를 독립 표본의 유의확률로 읽지 않는다.","small"))
        ids=[i for g in main_groups for i in g["completed_jobs"]]
        op_rows=[]
        for g in main_groups:
            for k in [1,3]:
                selected=[r for r in real["method_macros"] if r["id"] in g["completed_jobs"] and r["method"]=="kmeans" and r["standardize"] and r["k"]==k]
                op_rows.append([g["semantics"]+f" / std K{k}",f"{100*mean(selected,'test_old_fpr_cal5'):.2f}%",f"{100*mean(selected,'test_new_fpr_cal5'):.2f}%",f"{100*mean(selected,'combined_tpr_cal5'):.2f}%"])
        story.append(table(["정상 q95로 임계값 고정","기존 정상 FPR","신규 정상 FPR","공격 TPR"],op_rows,[179,105,110,105]))
        story.append(Spacer(1,7))
        story.append(KCurve(real["method_macros"],ids))
        story.append(p("K=3만의 장점과 raw/std 차이를 구분해 읽는다. 모든 K를 시험한 표는 탐색 결과이며, 최종 시험 AUC가 가장 높은 K를 골라 확증 성능이라고 제시할 수 없다. K 선택 규칙은 별도의 정상 개발 자료와 새 확인 분할에서 고정해야 한다."))
    else:story.append(p("실제 연구가 아직 완료되지 않았다. 중간 검토본이다."))

    section(story,9,"학습 레시피와 IID 대조의 범위")
    if real:
        protocol=json.loads((root/"campaign_v1/protocol_frozen.json").read_text(encoding="utf-8"))
        planned={}
        for job in protocol["jobs"]:
            key=(job["domain"],job["semantics"],job["kind"],job["lambda"])
            if key[0].startswith("noniid") and key[2]=="norm" and key[3]==10:continue
            planned[key]=planned.get(key,0)+1
        rows=[]
        matched=[r for r in real["job_contrasts"] if r["domain"].startswith("noniid") and r["semantics"]=="parallel" and r["kind"]=="norm" and r["lambda"]==10 and r["split"]==20261130]
        if matched:
            rows.append(["Non-IID / norm / lambda10 대조",f"{len(matched)}/3",f(mean(matched,"CEN_standardized_K1_auc")),f(mean(matched,"standardized_K3_auc")),points(mean(matched,"K_effect_std")),points(mean(matched,"K_effect_raw"))])
        for key,n in planned.items():
            g=next((g for g in real["group_summaries"] if (g["domain"],g["semantics"],g["kind"],g["shrink_lambda"])==key),None)
            label=("IID" if key[0].startswith("IID") else "Non-IID")+f" / {key[2]} / lambda{key[3]:g}"
            if g:rows.append([label,f"{g['K_effect_std']['n']}/{n}",f(g["CEN_standardized_K1_auc"]["mean"]),f(g["standardized_K3_auc"]["mean"]),points(g["K_effect_std"]["mean"]),points(g["K_effect_raw"]["mean"])])
            else:rows.append([label,f"0/{n}","미완료","미완료","미완료","미완료"])
        story.append(table(["별도 학습 조건","완료/계획","std K1","std K3","K 효과 std","K 효과 raw"],rows,[169,65,68,68,65,64]))
    story.append(Spacer(1,13));story.append(p("학습 대조는 기준 분할 한 개와 동일한 세 실행 시드를 사용한다. lambda10 대조 행도 그 분할만 집계했다. K 효과는 각 인코더를 고정한 K3-K1 AUC 포인트다. 완료 모델만 집계하며 계획 횟수를 완료 횟수로 합산하지 않았다."))
    story.append(p("표의 학습 레시피는 사전에 고정한 순서로 실행했으며, 시험 성능이 좋아 보이는 조건을 골라 재학습하거나 나쁜 결과를 제외하지 않았다. 같은 원자료의 반복 분할이라 학습 조건 사이 차이가 외부 일반화를 증명하는 것은 아니다."))
    story.append(p("squared/lambda10은 코드의 복원 MSE를 유지한 수축 형태 통제이며 원문 lambda10의 직접 재현이 아니다. IID/Non-IID는 원래 prepared 분할을 사용했다. 표본 구성도 달라 두 분할의 차이를 이질성 하나의 인과효과로 확정하지 않는다."))
    if real:
        unshrunk=[r for r in real["job_contrasts"] if r["domain"].startswith("noniid") and r["semantics"]=="parallel" and r["kind"]=="norm" and r["lambda"]==0 and r["split"]==20261130]
        if len(unshrunk)==3:
            story.append(p(f"같은 기준 분할의 수축 없는 lambda0에서도 std K1 {mean(unshrunk,'CEN_standardized_K1_auc'):.4f} -> K3 {mean(unshrunk,'standardized_K3_auc'):.4f}로 K 이득이 남았다. 수축 손실은 다중 중심점 이득의 필요조건이 아니었다. 이 한 분할의 학습 결과를 모든 자료의 최적 lambda로 일반화하지 않는다.","small"))
    if real:
        primary_ids={i for g in real["group_summaries"] if g["domain"].startswith("noniid") and g["kind"]=="norm" and g["shrink_lambda"]==10 for i in g["completed_jobs"]}
        head_rows=[]
        for method,k,label,cost in [("kmeans",1,"단일 중심점","O(d)"),("kmeans",3,"K-means 3","O(Kd)"),
                                    ("radius_shrink",3,"군집 반지름 보정","O(Kd)"),("diag_gmm",3,"대각 GMM 3","O(Kd)"),
                                    ("mahalanobis_shrink",1,"공분산 단일 중심점","O(d^2)")]:
            a=[r for r in real["method_macros"] if r["id"] in primary_ids and r["method"]==method and r["k"]==k and r["standardize"]]
            if a:head_rows.append([label,f(mean(a,"combined_auc")),f"{100*mean(a,'test_new_fpr_cal5'):.2f}%",f"{100*mean(a,'combined_tpr_cal5'):.2f}%",cost])
        story.append(p("추가 탐지기의 실제 절충","sub"))
        story.append(table(["탐지기 (std 공간)","AUC","신규 FPR","공격 TPR","점수 비용"],head_rows,[155,75,90,90,89]))
        story.append(p("완료된 주 설정의 동일 인코더별 결과를 평균했다. 반지름 보정은 별도 정상 반지름 풀을 추가로 사용한다. AUC가 높아도 FPR·TPR을 모두 개선했다고 해석하지 않는다. 전체 순위에서 최종 시험 승자를 채택하지 않았으며 비용은 점수 계산의 차수다.","small"))

    section(story,10,"다봉성인가, 전역 상관구조의 근사인가")
    story.append(p("첫 실제 실행에서 공분산을 고려한 K1도 K3에 가까운 결과를 보여, 전역 타원형 분포의 보정이 원인일 수 있다는 가설을 추가했다. 이 후속 가설은 첫 결과를 본 뒤 세웠으므로 탐색적 분석으로 표시한다. 새 조건을 사후에 사전 등록한 것처럼 표현하지 않는다."))
    if white:
        story.append(table(["사전 고정 축소율","K1 AUC","K3 AUC","K 효과 (포인트)"],[[r["alpha"],f(r["K1_auc"]),f(r["K3_auc"]),points(r["K_effect"])] for r in white.get("primary_standardized",[])],[124,125,125,125]))
        story.append(p(f"표는 Non-IID/norm/lambda10 주 비교 {white.get('primary_jobs',18)}개 인코더의 평균이다. 전체 후속 평가 {white.get('completed_jobs',0)}개와 구분한다. C_alpha=(1-alpha)C+alpha tr(C)/d I로 보정하고 그 역행렬의 제곱근으로 좌표를 바꿔 K1/K3에 같은 거리를 적용했다. alpha=1은 원래 std 거리와 같은 순서이며, 작은 alpha는 상관구조를 더 반영한다.","small"))
    story.append(p("군집별 분산 분해, 정상과 공격의 제곱 거리 감소, 정상-공격 쌍의 순서 변화를 추가로 계산했다. 군집 간 퍼짐이 크더라도 등가 공분산 Gaussian에서도 비슷한 분할 정도가 나올 수 있다. 따라서 수치 하나로 ‘정상 모드 세 개가 발견됐다’고 결론내리지 않는다."))
    diag=[g for g in geometry["groups"] if g["domain"].startswith("noniid") and g["kind"]=="norm" and g["shrink_lambda"]==10]
    if diag:
        detail=" / ".join(f"{g['semantics']} {g['mean_effective_rank']:.2f}" for g in diag)
        story.append(p("정상 잠재 공분산의 유효 차원 r_eff=tr(C)^2/tr(C^2)를 사후 진단했다. 표준화된 11차원 표현의 평균 유효 차원은 "+detail+"였다. 강한 차원 간 의존성의 진단이며 단봉성 또는 모드 개수의 증명은 아니다.","small"))
    if extra:
        story.append(p(extra.get("headline","후속 검산 결과는 부록 JSON에 기록했다.")))
        rows=extra.get("capacity_table",[])
        if rows:
            small=next(r for r in rows if r["capacity"]==32);full=next(r for r in rows if r["capacity"]=="full")
            story.append(p(f"기준 분할 6개 인코더에서 정상 참조 수만 바꾸고 표준화 통계는 고정했다. std K3 AUC는 참조 32개에서 {small['K3_auc']:.4f}, 전체에서 {full['K3_auc']:.4f}였다. 전체 용량·초기화 표는 JSON에 보관했다. 초기화 안정성과 의미 있는 모드의 존재도 서로 다른 질문이다.","small"))
    unimodal_path=results/"unimodal_covariance_summary.json"
    if unimodal_path.exists():
        uni=json.loads(unimodal_path.read_text(encoding="utf-8"))
        story.append(p("정상 모드가 하나여도 K가 좋아지는 반례","sub"))
        story.append(p("설명용 합성 통제에서 정상은 정확히 하나의 영평균 Gaussian이다. 두 주변 분산은 1로 고정하고 상관계수만 바꾼다. 공격은 짧은 축의 단위 거리 부근에 고정했다. 각 칸은 10개 생성 시드의 평균이며 실제 N-BaIoT 성능이 아니다.","small"))
        story.append(table(["정상 상관계수","std K1","std K3","전체 공분산 K1","전체 공분산 K3"],[[r["correlation"],f(r["std_K1_auc"]),f(r["std_K3_auc"]),f(r["cov_K1_auc"]),f(r["cov_K3_auc"])] for r in uni["summary"]],[99,90,90,110,110]))
        story.append(p("강한 상관관계의 단봉 정상에서도 K3의 이득이 생겼고 공분산 K1은 이를 더 잘 설명했다. 따라서 K 효과에서 다봉성을 역으로 추론할 수 없다. 상관 변화는 공격의 상대적 분리도도 바꾸므로 모든 분포의 성능 우월성으로 읽지 않는다.","small"))

    section(story,11,"외부 RT-IoT2022에서 드러난 적용 범위")
    story.append(p("기존 프로젝트에서 내려받아 탐색했던 RT-IoT2022에 새 해시 그룹 분할을 고정했다. 중앙 정상 전용 SAE의 숫자 특징 -> 50 -> 11 표현에서 비교한다. 이 실험은 연합학습 성능 재현이 아니며, 한 번도 사용하지 않은 확증용 외부 자료도 아니다. [7]"))
    if ext:
        rows=[]
        for mode,lam in sorted({(r["mode"],r["shrink_lambda"]) for r in ext["contrasts"]}):
            a=[r for r in ext["contrasts"] if r["mode"]==mode and r["shrink_lambda"]==lam]
            rows.append(["log+표준화" if mode.startswith("signed") else "표준화",lam,points(mean(a,"K_effect_raw")),points(mean(a,"K_effect_std"))])
        story.append(table(["입력 전처리","lambda","raw K 효과","std K 효과"],rows,[159,90,125,125]))
        story.append(p("각 칸은 3개 초기화의 K3-K1 평균 AUC 포인트다. 중심점 수만 바꾼 효과이며 서로 다른 전처리의 절대 성능을 이 표에서 비교하지 않는다.","small"))
        primary_ext=[r for r in ext["summary"] if r["mode"]=="raw_standard" and r["shrink_lambda"]==10 and r["standardize"] and r["k"] in [1,3]]
        if len(primary_ext)==2:
            a=next(r for r in primary_ext if r["k"]==1);b=next(r for r in primary_ext if r["k"]==3)
            story.append(p(f"예를 들어 원 입력 표준화/lambda10 조건의 std K1 AUC는 {a['pooled_auc']:.5f}, std K3은 {b['pooled_auc']:.5f}였다. 이득이 작았다는 사실을 정보 소실이나 탐지 실패로 바꾸어 말하지 않는다. 이 조건에서는 단일 중심점도 높은 AUC를 보였다.","small"))
        manifest=ext["data_manifest"]
        story.append(p(f"실제 CSV의 정상 라벨은 Thing_Speak, MQTT_Publish, Wipro_bulb다. 인덱스·proto·service·정답 열을 제외한 숫자 특징 {manifest['numeric_features']}개를 사용했다. 공격은 유형별 최대2,000개를 소스 행 해시로 고정 표집하며 희소 SSH 37개와 FIN 28개를 모두 포함했다."))
        story.append(p("전처리와 수축 강도에 따라 K 효과가 거의 사라지거나 악화하는 조건이 있다. 이 결과는 다중 중심점의 보편적 우월성에 대한 반례다. 강한 수축이 정보 소실을 일으켰다는 인과는 별도 표현 진단 없이 단정하지 않는다. 공격별 AUC와 TPR도 보관해 많은 공격에 가려진 실패를 확인한다."))

    section(story,12,"후속 개발은 가설을 확인한 뒤 선택한다")
    story.append(p("우선 같은 척도에서 K의 효과가 남는지 확인하고, 공분산 보정 뒤에도 이득이 남는지 본다. 이후 군집 반지름과 K 선택을 발전시킨다. 중심점 수만 고정해 무조건 늘리는 방향보다 적용 조건을 설명하는 연구가 된다."))
    story.append(table(["후보","검증할 이유와 한계"],[
        ["군집별 반지름 점수","같은 거리라도 촘촘한 군집과 넓은 군집의 의미가 다름. 별도 정상 반지름 자료와 독립 임계값 보정이 필요."],
        ["작은 군집의 반지름 축소 추정","n/(n+30) 비중으로 전체 반지름 쪽에 보정하는 후보를 비교. 휴리스틱이며 최적성·분포 변화 FPR 보장이 아님."],
        ["공분산 거리 / GMM","전역 비구형 구조나 군집별 밀도 차이를 분리. 복잡한 모델의 추가 이득과 수치 안정성을 함께 비교."],
        ["정상 전용 K 선택","WSS만으로 고를 수 없음. 정상 검증·군집 안정성·표본 수·비용을 고려하고 K1로 돌아갈 조건을 정의." ]],[164,335]))
    story.append(Spacer(1,13));story.append(p("AUC와 운영 성능은 구분한다. 정상 q95로 정한 임계값에서 신규 정상 FPR이 커질 수 있고, 더 작은 반지름이나 더 많은 중심점이 공격 TPR도 바꾼다. 신규 정상과 공격의 분포가 다르면 5% 오탐 보장을 주장할 수 없다."))
    story.append(p("거리 점수는 O(Kd), 적합은 대략 O(nKd x 반복 x 재시작)다. d=11, K=3의 FP32 중심점 자체는 132B지만 scaler·인코더·런타임은 별도다. 거리 연산량 세 배는 전체 추론 시간 세 배를 뜻하지 않는다. 원 코드의 time 분기는 ndarray.append 경로에 문제가 있어 실측 비용의 근거로 사용하지 않았다."))

    section(story,13,"같은 SAE 기능에서 좌표축만 바꾼 통제")
    story.append(p("이 후속 통제는 회전 불변성에서 도출한 탐색 가설이다. 잠재벡터를 직교행렬 Q로 회전하고 디코더를 반대 회전으로 보정하면 복원 함수와 수축 손실이 유지된다. 원래 거리와 군집 구조도 유지된다."))
    story.append(p("h' = Q h,  Q^T Q = I\nD'(h') = D(Q^T h') = D(h)\n||Qh||_2 = ||h||_2\n||Qh-Qc_k||_2 = ||h-c_k||_2","formula"))
    story.append(p("raw L2와 회전시킨 raw 중심점은 같은 점수를 준다. 반면 차원별 표준화는 회전과 일반적으로 교환되지 않으므로 원래 CEN과 std K-means는 다른 점수를 낼 수 있다. 복원 MSE가 유지되므로 MSEAvg의 평가도 구분하지 못하지만 탐지 AUC는 달라질 수 있다. 표현 평가와 탐지 척도의 정합성을 확인해야 하는 이유다."))
    if rotation["summary"]:
        story.append(table(["표준화 탐지기","현재 좌표 AUC","회전 최소 평균","회전 최대 평균"],[[f"K{r['k']}",f(r["original_std_auc"]),f(r["mean_rotation_min"]),f(r["mean_rotation_max"])] for r in rotation["summary"]],[149,116,117,117]))
        story.append(p(f"완료된 {len(rotation['completed_jobs'])}개 고정 인코더. 모델별 20회전의 최소/최대 AUC를 평균했다. 같은 회전을 10클라이언트에 적용한다. 최대값은 채택할 모델의 성능이 아니라 좌표 의존성의 진단이며, 모든 회전은 같은 시험 자료를 재사용한다.","small"))
        story.append(p(f"raw K3 거리의 최대 상대 수치 차이는 {rotation['max_raw_distance_relative_error']:.2e}였다. 회전 후 중심점도 함께 회전해 동일 거리임을 검사했다.","small"))
    check=HERE/"results/rotation_reconstruction_check.json"
    if check.exists():
        cr=json.loads(check.read_text(encoding="utf-8"))
        story.append(p(f"실제 저장된 SAE의 encoder/decoder 선형층도 바꾸어 원본 입력 {cr['rows']}행에서 검산했다. 최대 복원 차이는 {cr['max_reconstruction_error']:.2e}, 수축 손실 차이는 {cr['shrink_loss_error']:.2e}였다. 이는 부동소수점 오차 안에서 같은 기능을 보존한 개입이다."))
    story.append(p("따라서 K 효과, 거리 척도 효과, 표현 학습 효과를 한 가지 원인으로 묶으면 안 된다. 회전 대조는 정상 다봉성의 유무를 판별하는 검사가 아니라 탐지기의 좌표 의존성을 식별하는 대조다."))

    candidate_path=HERE/"results/covariance_prototype_summary.json"
    if candidate_path.exists():
        candidate=json.loads(candidate_path.read_text(encoding="utf-8"))
        section(story,14,"후속 후보: 회전에 불변인 다중 중심점")
        story.append(p("좌표축 의존성 진단에서 도출한 사후 탐색 후보를 구현했다. raw 잠재벡터의 전체 공분산으로 먼저 거리를 보정하고 그 공간에 여러 중심점을 둔다. 군집별 퍼짐이 다르다는 가설은 별도 정상 반지름 풀로 보정한다. alpha=0.1, K1/K3, 반지름 보정 유무를 새 평가 전에 고정했다."))
        story.append(p("C_alpha = (1-alpha)Cov(h) + alpha*tr(Cov(h))/d*I\nu = C_alpha^(-1/2)(h-mu)\ns(h) = min_k ||u-c_k||_2 / r_k","formula"))
        story.append(p("반지름 미보정은 r_k=1이다. 보정 시 군집별 정상 q95를 n_k/(n_k+30) 비중으로 전체 q95 쪽에 축소 추정하고, 최종 임계값은 다시 독립 정상 보정 풀에서 정한다. 차원별 선표준화 후 축소 공분산을 쓰면 일반적인 회전 불변성이 깨지므로, 이 후보는 raw 공분산을 사용한다.","small"))
        rows=[]
        for item in candidate["summary"]:
            if item["k"]==1 and item["radius_correction"]:continue
            rows.append([f"K{item['k']} / "+("반지름 보정" if item["radius_correction"] else "보정 없음"),f(item["auc"]),f"{100*item['new_fpr']:.2f}%",f"{100*item['tpr']:.2f}%"])
        story.append(table(["전체 공분산 보정 후보","AUC","신규 FPR","공격 TPR"],rows,[199,100,100,100]))
        story.append(p(f"같은 주 비교 {candidate['models']}개 고정 인코더, {candidate['records']}개 클라이언트 지표. K1의 반지름 보정은 공통 양수로 나누는 것이라 AUC와 정상 q95 판정이 같았고, 이 대조 결과도 JSON에 보관했다.","small"))
        story.append(p("왜 회전에 불변인가","sub"))
        story.append(p("직교 회전 Q에 대해 C'_alpha=Q C_alpha Q^T이므로 u'=Qu다. 중심점은 c'_k=Qc_k로 대응하고 정상 거리로 구한 반지름도 같다. 따라서 s'(Qh)=s(h)이며 정상 보정 임계값도 같다. 이는 이상적인 산술에서의 성질이고, 유한 반복 적합의 수치 안정성은 별도로 확인했다."))
        story.append(p(f"기준 6개 인코더의 10클라이언트에서 고정 회전 5개를 적용하고 매번 탐지기를 처음부터 다시 적합했다. 총 {candidate['full_refit_rotation_comparisons']:,}개 대조의 최대 상대 점수 오차는 {candidate['max_relative_rotation_score_error']:.2e}, 최대 AUC 차이는 {candidate['max_abs_rotation_auc_delta']:.2e}였다. 기존 공분산 대조와 반지름 미보정 AUC도 일치했다."))
        story.append(p("반지름 보정으로 평균 AUC와 TPR이 조금 높아졌지만 신규 FPR도 커졌다. 이 후보의 장점은 원인에서 도출한 좌표 불변성과 명시적인 정상 기하 모델이다. 새 알고리즘의 발명, 모든 지표의 우월성, 분포 변화에서의 오탐 보장으로 주장하지 않는다."))

    section(story,15 if candidate_path.exists() else 14,"교수님께 설명할 가설과 근거")
    story.append(p("“기존 CEN은 로컬 정상 행동을 하나의 평균으로 표현합니다. 정상 행동이 서로 떨어진 집단이면, 정상 거리 안에 집단 사이의 간격도 포함되고 그 가운데 공격이 평균과 가까워 정상처럼 보일 수 있다는 가설을 세웠습니다.”"))
    story.append(p("“전체 분산을 군집 내부와 군집 사이 분산으로 나누면 이 가설을 수학적으로 설명할 수 있습니다. 다만 기존 구현은 표준화도 함께 바뀌었기 때문에, 같은 인코더에서 척도와 중심점 수를 나누어 비교했습니다. 전역 공분산을 고려한 단일 중심점도 대조해 다봉성과 비구형 구조의 설명을 구분했습니다.”"))
    story.append(p("“성공 조건뿐 아니라 정상 모드에 가까운 공격, 작은 정상 참조, 전처리와 수축에 따라 이득이 사라지는 조건을 함께 확인했습니다. 연구의 기여는 K-means 자체의 발명이 아니라, FedMSE의 정상 표현에 어떤 탐지 가정이 맞는지 설명하고 개선 조건을 검증하는 데 있습니다.”"))
    if candidate_path.exists():
        story.append(p("“그 원인 진단에서 전체 공분산 공간의 다중 중심점과 정상 반지름 보정 후보를 구현했습니다. SAE 기능을 보존한 좌표 변화에 탐지 결과도 유지되도록 설계하고 실제 재적합으로 검산했습니다. 좌표 안정성과 탐지율·오탐률의 절충을 함께 연구하는 방향으로 발전시킬 수 있습니다.”"))
    story.append(p("근거의 강도","sub"))
    story.append(table(["주장","근거 수준"],[
        ["단일 평균 거리는 BSS를 포함","같은 유클리드 공간에서 정확한 항등식."],
        ["K 변경이 해당 출력에 미친 효과","고정 인코더·동일 자료·동일 척도의 직접 개입 비교."],
        ["다봉성이 실제 개선의 원인","가설. 공분산 대조와 정상 구조·점수 순서 증거를 함께 확인."],
        ["공분산 후보의 좌표 불변성","직교 변환의 수학적 관계와 1,200개 전체 재적합 대조. 성능 우월성의 증명은 아님."],
        ["K3이 최적 / 외부 일반화 / 운영 준비","이번 비교만으로 입증하지 않음. 새 확인 자료와 사전 고정 선택 규칙 필요."]],[220,279]))
    story.append(Spacer(1,13));story.append(p("재현 자료에는 소스 스냅샷, 분할 ID, 입력 파일 해시, 라운드 체크포인트, 정상 보정 지표와 모든 후보 결과를 보관한다. 실패와 악화 조건을 지운 뒤 성능 향상만 남기지 않는다."))

    section(story,16 if candidate_path.exists() else 15,"출처와 재현 위치")
    refs=[
        ("[1] FedMSE (Nguyen & Beuran, 2025)","https://arxiv.org/html/2410.14121v2","원래 SAE-CEN, MSEAvg, Eq.4와 알고리즘."),
        ("[2] Deep Multi-sphere SVDD (Ghafoori & Leckie, SDM 2020)","https://doi.org/10.1137/1.9781611976236.13","다중 정상 모드와 여러 구를 사용하는 일차 선행연구."),
        ("[3] DAGMM (Zong et al., ICLR 2018)","https://openreview.net/forum?id=BJJLHbb0-","잠재 표현과 혼합 밀도를 함께 학습하는 선행연구."),
        ("[4] scikit-learn: K-means / StandardScaler","https://scikit-learn.org/stable/modules/clustering.html#k-means","WSS 목적, 군집 가정. StandardScaler 공식 문서도 함께 대조."),
        ("[5] k-means++ (Arthur & Vassilvitskii, SODA 2007)","https://research.google/pubs/k-means-the-advantages-of-careful-seeding/","초기화와 재시작 점검의 근거. AUC 보장 문헌은 아님."),
        ("[6] AF-BKM (Al Saleh & Azar, IoT 2026)","https://doi.org/10.3390/iot7030067","경량 정상 통계 기반 연합 탐지와 임계값/집계 보정의 가까운 연구."),
        ("[7] UCI RT-IoT2022 / N-BaIoT","https://archive.ics.uci.edu/dataset/942/rt-iot2022","공식 자료 출처. 실제 전처리·역할·표본 수는 본 연구 manifest 기준."),
        ("[8] 사물인터넷 프로젝트2 8조 발표자료","https://docs.google.com/presentation/d/1z8Fah7thfmsNI8uRMlC3csypN24pXoAQjhunp-KOCoU","2026-11-30 연결 도구로 읽은 최신 41장. K-means 관련 32~33쪽."),
    ]
    for title,url,desc in refs:
        TEXT.append(f"{title}\n{url}\n{desc}")
        story.append(Paragraph(f"<b>{escape(title)}</b><br/><link href='{escape(url)}' color='#2156ab'>{escape(url)}</link><br/>{escape(desc)}",ST["small"]))
    story.append(p("코드와 결과","sub"))
    story.append(p("작업 폴더: research/kmeans_causality\n실험 데이터·체크포인트: C:/Users/dlwls/LocalProjects/fedmse_kmeans_20261130\n요약: results/real_summary.json, external_summary.json\n이론 상세: RESEARCH_NOTES.txt\n고정 잠재벡터 재평가: frozen_latent_ablation.py","small"))
    story.append(p("실제 데이터 재평가 예시: Python에서 summarize_real_campaign.py --root <실험 폴더>를 실행한다. 각 campaign_v1/job_XX/complete.json이 있는 모델만 집계한다. 전체 재학습은 run_real_campaign.py의 고정 프로토콜과 GPU 환경을 확인한 뒤 재개한다. 이전 연구 파일은 덮어쓰지 않는다.","small"))
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/("FedMSE_KMeans_Causality_DRAFT.pdf" if draft else "FedMSE_KMeans_Causality_Research_20261130.pdf")
    def footer(c,doc):
        c.saveState();c.setStrokeColor(colors.HexColor("#d5dfeb"));c.line(48,35,547,35)
        c.setFont("Malgun",8);c.setFillColor(MUTED);c.drawString(48,22,"FedMSE / 다중 중심점 원인 분석 / 2026-11-30")
        c.drawRightString(547,22,str(doc.page));c.restoreState()
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=48,rightMargin=48,topMargin=43,bottomMargin=47,
                         title="FedMSE 다중 중심점 원인 분석",author="IoT 프로젝트2 연구 메모")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    textpath=WS/"output/FedMSE_KMeans_Causality_Research_20261130.txt"
    textpath.write_text("\n\n".join(TEXT),encoding="utf-8-sig")
    reader=PdfReader(path)
    print(json.dumps(dict(path=str(path),pages=len(reader.pages),chars=sum(len(p.extract_text()) for p in reader.pages)),ensure_ascii=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True);parser.add_argument("--draft",action="store_true")
    a=parser.parse_args();build(a.root,a.draft)
