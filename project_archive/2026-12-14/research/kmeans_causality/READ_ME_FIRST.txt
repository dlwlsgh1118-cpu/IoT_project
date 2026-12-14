FedMSE K-means 원인 분석 자료 사용법

아래 report/와 research/ 경로는 배포 ZIP의 압축 해제 루트 기준이다.
원 작업 폴더에서는 PDF가 output/pdf/, 코드는 research/kmeans_causality/에 있다.
ZIP에는 코드·지표·가중치 체크포인트·합성 데모를 넣었다. 실제 원본 CSV와
대용량 잠재 배열은 ZIP에 중복 포함하지 않고 아래 LocalProjects 경로에 보관했다.

1. 먼저 읽을 것
   report/FedMSE_KMeans_Causality_Research_20261130.pdf
   RESEARCH_NOTES.txt: 수학적 가설과 원 코드 감사의 상세 메모.
   results/real_summary.json: 완료한 실제 데이터 실험만 집계한 결과.
   results/external_summary.json: RT-IoT2022 보조 연구. 연합학습 재현이 아니다.

2. 가벼운 재현 (NumPy만 필요)
   research/kmeans_causality 폴더로 이동한 뒤 다음을 실행한다.
     python analyze.py
   원 브랜치의 저장된 결과를 다시 집계하고, 중심점 효과/척도 효과/반례를
   보여주는 280개 합성 적합을 실행한다. 실제 N-BaIoT 재학습은 하지 않는다.
   합성 결과는 결과 파일명과 JSON에서 명시적으로 구분한다.

3. 자신의 고정 잠재벡터로 확인
     python frozen_latent_ablation.py --input sample.npz --output result.json
   기본 백엔드는 검증한 NumPy 구현이다. scikit-learn을 사용할 수 있는 환경은
   --backend sklearn을 명시할 수 있다. 두 구현의 비트 단위 일치를 주장하지 않는다.
   입력 배열: train_normal, calibration_normal, test_normal, test_attack.
   행 ID 배열: train_ids, calibration_ids, test_normal_ids, test_attack_ids.
   ID가 중복되면 거부한다. 실제 표본/특징의 누출 검증은 데이터 제공자도 해야 한다.
   시험 성능을 보고 K나 체크포인트를 고른 뒤 그 성능을 확증 결과로 쓰지 않는다.

4. 실제 데이터 연구
   원 실험 경로:
     C:/Users/dlwls/LocalProjects/fedmse_kmeans_20261130
   campaign_v1/protocol_frozen.json이 고정한 조건과 소스 해시를 확인한다.
   job_XX/complete.json이 있는 모델만 최종 성능 표에 포함한다.
   부분 완료 모델의 resume.pt와 history.json은 재개용이며 완료 평가가 아니다.
   run_real_campaign.py: 별도 GPU 학습 및 탐지층 비교.
   run_external_rt.py: 중앙 SAE의 외부 코퍼스 보조 비교.
   run_head_followups.py: 정상 참조 수/초기화/분산 분해 검증.
   run_whitening_control.py: 첫 결과 후 추가한 공분산 대조.
   run_rotation_control.py: SAE 기능을 보존한 회전 대조.
   verify_campaign.py: 원본 해시, 저장 가중치, 별도 forward 및 AUC 검산.
   verify_rotation_reconstruction.py: 실제 SAE의 회전 전후 기능 검산.
   covariance_prototype.py: raw 전체 공분산 공간의 다중 중심점/반지름 후보.
   run_covariance_prototype.py: 주 비교 18개 인코더의 사후 후보 평가와
     처음부터 재적합한 1,200개 회전 대조. 별도 plan_frozen.json을 보관한다.
   results/covariance_prototype_summary.json: 모든 후보 결과. 좌표 불변성이
     모든 지표의 우월성이나 알고리즘 신규성을 뜻하지는 않는다.
   unimodal_covariance_control.py: 정상 모드가 하나인 Gaussian의 상관만
     바꾼 120개 합성 적합. K 이득만으로 다봉성을 추론할 수 없다는 반례.

5. 집계와 보고서
     python summarize_real_campaign.py --root <실험 경로>
     python summarize_external.py --root <실험 경로>
     python summarize_followups.py --root <실험 경로>
     python build_report.py --root <실험 경로>
   보고서에는 reportlab/pypdf와 Windows Malgun/Consolas 글꼴을 사용한다.
   make_figures.py는 Matplotlib로 PNG/SVG 그래프를 만든다.
   GPU 학습과 자료 준비 스크립트는 원 연구 컴퓨터의 경로를 명시하므로
   다른 컴퓨터에서는 데이터 및 실행 파일 경로를 먼저 조정해야 한다.

6. 해석
   핵심은 고정 인코더와 같은 거리 척도에서 K1/K3을 비교하는 것이다.
   K3이 좋아졌다는 사실만으로 정상 모드가 세 개였다는 결론은 나오지 않는다.
   공분산, 좌표 회전, 작은 정상 참조, 외부 실패 조건을 함께 확인한다.
   반복 실행/클라이언트/회전은 서로 독립된 통계 표본이 아니다.
   원 저장소, 원 발표자료, 원 데이터는 수정하지 않았다.
