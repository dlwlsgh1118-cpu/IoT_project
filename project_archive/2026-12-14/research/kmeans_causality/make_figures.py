"""Export standard Matplotlib figures from complete research summaries."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter

HERE=Path(__file__).resolve().parent;WS=HERE.parents[1]
font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgun.ttf")
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white",
                     "savefig.facecolor":"white","svg.fonttype":"none"})
BLUE="#2456a6";GREEN="#087f72";ORANGE="#c66a25";RED="#b64450"

def load(name):return json.loads((HERE/"results"/name).read_text(encoding="utf-8"))
def mean(v):return float(np.mean(v))
def semiless_sd(v):return float(np.std(v,ddof=1)) if len(v)>1 else 0.
def export(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=220,bbox_inches="tight")
    fig.savefig(out/(name+".svg"),bbox_inches="tight");plt.close(fig)

def main(draft):
    out=WS/("tmp/kmeans_figures_draft" if draft else "output/figures/kmeans_causality_20261130")
    out.mkdir(parents=True,exist_ok=True)
    real=load("real_summary.json");white=load("whitening_summary.json");external=load("external_summary.json")
    groups=[g for g in real["group_summaries"] if g["domain"].startswith("noniid") and g["kind"]=="norm" and g["shrink_lambda"]==10]
    fig,axes=plt.subplots(1,len(groups),figsize=(6.1*len(groups),4.8),squeeze=False)
    cells=[("CEN\n표준화 K1","CEN_standardized_K1_auc"),("raw K1","raw_K1_auc"),("표준화 K3","standardized_K3_auc"),("raw K3","raw_K3_auc")]
    for ax,g in zip(axes[0],groups):
        y=[g[key]["mean"] for _,key in cells];sd=[g[key]["sd"] or 0 for _,key in cells]
        for i,(value,error,color) in enumerate(zip(y,sd,[BLUE,ORANGE,GREEN,ORANGE])):
            ax.errorbar(i,value,yerr=error,fmt="o",markersize=7,capsize=4,color=color,linewidth=1.4)
        ax.set_xticks(range(4),[label for label,_ in cells]);ax.set_ylabel("시험 macro ROC-AUC")
        ax.set_ylim(max(0,min(y)-max(sd)-.008),min(1,max(y)+max(sd)+.006))
        ax.set_title(f"{g['semantics']} / 완료 모델 {g['raw_K1_auc']['n']}개")
        for i,value in enumerate(y):ax.text(i,value+sd[i]+.0004,f"{value:.4f}",ha="center",fontsize=10)
        ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.suptitle("중심점 수와 잠재 표준화를 분리한 고정 인코더 비교",fontsize=15,y=1.03)
    fig.text(.02,-.025,"오차 막대: 모델 반복의 표본 SD. 같은 클라이언트와 원자료를 공유하며 독립 표본의 신뢰구간이 아니다.",fontsize=9)
    fig.tight_layout();export(fig,out,"01_factorial_control")

    fig,axes=plt.subplots(1,2,figsize=(12.5,4.7))
    ks=[1,2,3,4,6,8]
    for g in groups:
        for std,color in [(False,BLUE),(True,GREEN)]:
            a=[r for r in real["method_macros"] if r["id"] in g["completed_jobs"] and r["method"]=="kmeans" and r["standardize"]==std]
            y=[mean([r["combined_auc"] for r in a if r["k"]==k]) for k in ks]
            axes[0].plot(ks,y,marker="o",linestyle="-" if g["semantics"]=="serial" else "--",color=color,label=f"{g['semantics']} / {'std' if std else 'raw'}")
    axes[0].set(title="K를 늘릴 때의 조건부 변화",xlabel="중심점 수 K",ylabel="시험 macro ROC-AUC");axes[0].legend(fontsize=9);axes[0].grid(alpha=.15)
    w=[r for r in white["all_records"] if r["domain"].startswith("noniid") and r["kind"]=="norm" and r["lambda"]==10 and r["standardize"]]
    for g in groups:
        gains=[]
        for alpha in [.01,.1,1.]:
            vals=[]
            for job in g["completed_jobs"]:
                one=[r["auc"] for r in w if r["job"]==job and r["covariance_shrinkage"]==alpha and r["k"]==1]
                three=[r["auc"] for r in w if r["job"]==job and r["covariance_shrinkage"]==alpha and r["k"]==3]
                if len(one)==10 and len(three)==10:vals.append(mean(three)-mean(one))
            gains.append(100*mean(vals) if vals else np.nan)
        axes[1].plot([.01,.1,1.],gains,marker="o",label=g["semantics"])
    axes[1].set_xscale("log");axes[1].axhline(0,color="#999999",linewidth=.8)
    axes[1].set_xticks([.01,.1,1.],labels=["0.01","0.1","1"])
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].set(title="공분산 보정 후 남는 K3-K1 효과",xlabel="공분산 축소율 alpha (1=등방 거리)",ylabel="AUC 포인트");axes[1].legend();axes[1].grid(alpha=.15)
    fig.suptitle("여러 정상 모드와 전역 상관구조의 근사를 구분한다",fontsize=15,y=1.03)
    fig.text(.02,-.025,"공분산 후속 비교는 첫 결과를 본 뒤 추가한 탐색 분석이다. alpha를 시험 성능으로 선택하지 않았다.",fontsize=9)
    fig.tight_layout();export(fig,out,"02_k_and_covariance")

    modes=sorted({(r["mode"],r["shrink_lambda"]) for r in external["contrasts"]})
    values=[];labels=[]
    for mode,lam in modes:
        a=[r for r in external["contrasts"] if r["mode"]==mode and r["shrink_lambda"]==lam]
        values.append([100*mean([r[key] for r in a]) for key in ["K_effect_raw","K_effect_std"]])
        labels.append(("log+표준화 입력" if mode.startswith("signed") else "표준화 입력")+f" / lambda={lam:g}")
    values=np.array(values);lim=max(abs(values.min()),abs(values.max()),.01)
    fig,ax=plt.subplots(figsize=(8.2,5.2));im=ax.imshow(values,cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect="auto")
    ax.set_xticks([0,1],["raw 잠재 거리","표준화 잠재 거리"]);ax.set_yticks(range(len(labels)),labels)
    for i in range(len(labels)):
        for j in range(2):ax.text(j,i,f"{values[i,j]:+.3f}",ha="center",va="center",color="white" if abs(values[i,j])>.65*lim else "#18243b")
    ax.set_title("외부 RT-IoT2022: K3-K1 효과의 성공 조건과 반례",pad=14)
    fig.colorbar(im,ax=ax,label="AUC 포인트")
    fig.text(.02,-.025,"각 칸은 초기화 3개의 평균. 중앙 SAE 보조 연구이며 연합학습 재현이나 미사용 자료의 확증 시험은 아니다.",fontsize=9)
    fig.tight_layout();export(fig,out,"03_external_conditions")

    fig,ax=plt.subplots(figsize=(7.5,5.2))
    for g,color in zip(groups,[BLUE,GREEN]):
        pair=[]
        for k in [1,3]:
            a=[r for r in real["method_macros"] if r["id"] in g["completed_jobs"] and r["method"]=="kmeans" and r["standardize"] and r["k"]==k]
            x=100*mean([r["test_new_fpr_cal5"] for r in a]);y=100*mean([r["combined_tpr_cal5"] for r in a]);pair.append((x,y))
            ax.scatter(x,y,color=color,s=65,marker="o" if k==1 else "s");ax.annotate(f"{g['semantics']} K{k}",(x,y),xytext=(6,7),textcoords="offset points",fontsize=10,color=color)
        ax.annotate("",xy=pair[1],xytext=pair[0],arrowprops=dict(arrowstyle="->",color=color,lw=1.5))
    ax.axvline(5,linestyle=":",color="#999999",label="정상 보정 자료의 목표 5%")
    ax.set(xlabel="신규 정상 시험 오탐률 FPR (%)",ylabel="공격 탐지율 TPR (%)",title="AUC 향상과 운영 임계값의 절충은 다르다")
    ax.grid(alpha=.15);ax.legend(fontsize=9)
    fig.text(.02,-.025,"기존 정상의 독립 q95로 임계값을 정했다. 신규 분포에서 5% 오탐을 보장하는 규칙은 아니다.",fontsize=9)
    fig.tight_layout();export(fig,out,"04_operating_tradeoff")
    rotation_path=HERE/"results/rotation_summary.json"
    if rotation_path.exists():
        rotation=json.loads(rotation_path.read_text(encoding="utf-8"));all_rows=rotation["all_records"]
        deltas={1:[],3:[]}
        for job in rotation["completed_jobs"]:
            for k in [1,3]:
                a=[r for r in all_rows if r["job"]==job and r["k"]==k]
                baseline=mean([r["standardized_auc"] for r in a if r["rotation"]==-1])
                for i in range(20):deltas[k].append(100*(mean([r["standardized_auc"] for r in a if r["rotation"]==i])-baseline))
        if deltas[1]:
            fig,ax=plt.subplots(figsize=(8.7,5.1))
            b=ax.boxplot([[0.]*len(deltas[1]),deltas[1],[0.]*len(deltas[3]),deltas[3]],
                         tick_labels=["raw K1","표준화 K1","raw K3","표준화 K3"],patch_artist=True,
                         medianprops=dict(color="black",linewidth=1.4))
            for patch,color in zip(b["boxes"],[BLUE,ORANGE,BLUE,GREEN]):patch.set_facecolor(color);patch.set_alpha(.6)
            ax.axhline(0,color="#999999",linewidth=.8)
            ax.set(ylabel="현재 좌표 대비 AUC 변화 (포인트)",title="복원 함수와 수축 손실을 보존한 20회전의 영향")
            ax.grid(axis="y",alpha=.15)
            fig.text(.02,-.035,"raw의 0은 거리 불변성의 이론 기준이며 수치 거리로 검산했다. 같은 인코더의 회전은 종속된 진단 사례다.\n표준화 상자는 6모델 x 20회전의 실제 AUC 변화다. 회전 최대값을 새 탐지 모델의 성능으로 채택하지 않았다.",fontsize=9)
            fig.tight_layout();export(fig,out,"05_rotation_symmetry")
    # One exactly unimodal Gaussian: show the acceptance geometry directly.
    from analyze import fit_kmeans,squared_distances,auc
    from covariance_prototype import CovariancePrototype
    rng=np.random.default_rng(17022)
    root=np.linalg.cholesky(np.array([[1.,.99],[.99,1.]]))
    train=rng.normal(size=(2000,2))@root.T
    normal=rng.normal(size=(3000,2))@root.T
    attack=rng.normal(size=(3000,2))*.08+np.array([1.,-1.])/np.sqrt(2)
    calibration=rng.normal(size=(1000,2))@root.T
    mu=train.mean(0);sd=train.std(0);heads=[]
    for k in [1,3]:
        centers=fit_kmeans((train-mu)/sd,k)
        scorer=lambda x,c=centers:np.sqrt(squared_distances((x-mu)/sd,c).min(1))
        heads.append((f"차원별 표준화 K{k}",scorer,mu+centers*sd))
    head=CovariancePrototype(k=1,alpha=.1).fit(train)
    heads.append(("전체 공분산 K1",head.score,head.mean_+head.centers_@np.linalg.inv(head.whitener_)))
    xx,yy=np.meshgrid(np.linspace(-4.2,4.2,260),np.linspace(-4.2,4.2,260));grid=np.c_[xx.ravel(),yy.ravel()]
    fig,axes=plt.subplots(1,3,figsize=(13.4,5.5),sharex=True,sharey=True)
    for ax,(label,scorer,centers) in zip(axes,heads):
        q=float(np.quantile(scorer(calibration),.95));surface=(scorer(grid)/q).reshape(xx.shape)
        ax.contourf(xx,yy,surface,levels=[0,1],colors=["#e5edf9"],alpha=.85)
        ax.contour(xx,yy,surface,levels=[1],colors=[BLUE],linewidths=1.4)
        ax.scatter(normal[::4,0],normal[::4,1],s=5,color="#687b95",alpha=.3,label="단일 Gaussian 정상")
        ax.scatter(attack[:60,0],attack[:60,1],s=12,marker="x",color=RED,alpha=.7,label="고정 위치 공격")
        ax.scatter(centers[:,0],centers[:,1],s=60,marker="*",color=GREEN,zorder=5,label="중심점")
        ax.set_title(f"{label}\nAUC {auc(scorer(normal),scorer(attack)):.3f} / TPR {100*(scorer(attack)>q).mean():.1f}%",fontsize=11)
        ax.set(xlim=(-4.2,4.2),ylim=(-4.2,4.2),xlabel="잠재 좌표 1");ax.set_aspect("equal");ax.grid(alpha=.12)
    axes[0].set_ylabel("잠재 좌표 2");axes[2].legend(fontsize=8,loc="upper left")
    fig.suptitle("K3의 이득만으로 여러 정상 모드를 추론할 수 없다",fontsize=15,y=.99)
    fig.text(.02,.015,"설명용 생성 시드 1개. 정상은 평균 0, 분산 1, 상관 0.99인 단일 Gaussian. 파란 영역은 독립 정상 q95의 수용 영역이다.\n공격은 짧은 축의 단위 거리 부근에 고정했다. 실제 N-BaIoT 성능이나 시험 성능으로 선택한 임계값이 아니다.",fontsize=9)
    fig.tight_layout(rect=[0,.13,1,.95]);export(fig,out,"06_unimodal_geometry")
    print(str(out))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--draft",action="store_true");main(p.parse_args().draft)
