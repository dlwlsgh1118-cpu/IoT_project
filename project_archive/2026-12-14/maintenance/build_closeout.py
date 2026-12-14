"""Collect project documents and completed research without changing source files.

Generated slide renders, bytecode and Base64 copies are inventoried but omitted.
Historical presentation sources and assets are stored in a separate ZIP.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import zipfile

WS = Path(__file__).resolve().parents[1]
DATE = "2026-12-14"
BRANCH = "archive/project-closeout-2026-12-14"
TEXT = {".py", ".json", ".md", ".txt", ".csv", ".svg", ".log", ".ps1"}
SECRET_PATTERNS = {
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "github_token": re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "openai_key": re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    "aws_access_key": re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    "assigned_secret": re.compile(rb'''(?i)["'](?:access_token|refresh_token|client_secret|api_key|secret_key|password)["']\s*:\s*["'][^"'\s]{20,}["']'''),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def inspect_secret(data, label):
    found = [name for name, expression in SECRET_PATTERNS.items() if expression.search(data)]
    if found:
        raise RuntimeError(f"Credential-like content in {label}: {', '.join(found)} (values suppressed)")


def main(destination, study, repository):
    destination = destination.resolve()
    if not destination.is_relative_to(WS) or destination == WS or destination.exists():
        raise ValueError("Use a new destination directory inside this workspace")
    # Snapshot the source inventory before creating the destination.
    paths = sorted(path for path in WS.rglob("*") if path.is_file()
                   and not any(part in {"archive_ready", ".git", "__pycache__"} for part in path.relative_to(WS).parts))
    destination.mkdir(parents=True)
    coverage, copied, history_sources, excluded = [], [], [], collections.Counter()

    def copy(source, relative, record=None):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        if source.suffix.lower() in TEXT:
            inspect_secret(data, str(source.relative_to(WS)) if source.is_relative_to(WS) else source.name)
        shutil.copy2(source, target)
        copied.append(relative)
        if record is not None:
            record.update(storage="file", archive_path=relative)

    for path in paths:
        relative = path.relative_to(WS)
        parts = relative.parts
        record = dict(source=relative.as_posix(), bytes=path.stat().st_size, sha256=sha(path.read_bytes()))
        coverage.append(record)
        if len(parts) == 1 and path.suffix.lower() in {".docx", ".pdf"}:
            category = "planning" if path.suffix.lower() == ".docx" else "references"
            copy(path, f"documents/{category}/{path.name}", record)
        elif parts[0] == "research":
            copy(path, relative.as_posix(), record)
        elif parts[0] == "maintenance":
            copy(path, relative.as_posix(), record)
        elif parts[0] == "output" and "DRAFT" not in path.name:
            copy(path, relative.as_posix(), record)
        elif parts[0] == "tmp" and len(parts) > 2 and not parts[1].startswith("kmeans_") and parts[1] not in {"plan_qa", "plan_3_qa"}:
            if path.suffix.lower() == ".pdf":
                copy(path, "documents/presentation_history/" + Path(*parts[1:]).as_posix(), record)
            elif path.suffix.lower() in TEXT:
                inspect_secret(path.read_bytes(), relative.as_posix())
                history_sources.append((path, record))
            elif path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and not any(
                    part in {"renders", "source-renders", "final-renders", "repair"} for part in parts[2:-1]) and not re.match(
                    r"(?:(?:page|slide|out|output|final|source|repro|repro-final|script-page)[-_]?\d|(?:all[-_]|front[-_])?contact|header-check|sheet|thumb)", path.name, re.I):
                history_sources.append((path, record))
            else:
                reason = "presentation_render_or_base64_copy"
                record.update(storage="excluded", reason=reason)
                excluded[reason] += 1
        elif relative.as_posix() == "tmp/kmeans_finish_review.py":
            copy(path, "maintenance/legacy/kmeans_finish_review.py", record)
        elif relative.as_posix() == "tmp/kmeans_report_final_qa/contact.png":
            copy(path, "documents/qa/kmeans_report_final_contact.png", record)
        else:
            reason = "superseded_draft_or_generated_QA_cache"
            record.update(storage="excluded", reason=reason)
            excluded[reason] += 1

    history = destination / "documents/presentation_history/source_history_20261214.zip"
    history.parent.mkdir(parents=True, exist_ok=True)
    history_blobs = {}
    history_index = []
    with zipfile.ZipFile(history, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, record in history_sources:
            member = history_blobs.get(record["sha256"])
            if member is None:
                member = record["source"]
                history_blobs[record["sha256"]] = member
                archive.write(path, member)
            record.update(storage="presentation_source_zip", archive_path=history.relative_to(destination).as_posix(), member=member)
            history_index.append(dict(source=record["source"], member=member, sha256=record["sha256"]))
        archive.writestr("HISTORY_INDEX.json", json.dumps(history_index, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(history) as archive:
        assert archive.testzip() is None

    # The published research ZIP keeps checkpoints and detailed experiment JSON.
    # Also keep source-machine console logs and preparation manifests outside it.
    extra_study = []
    for path in sorted(study.iterdir()):
        if path.is_file() and path.suffix in {".json", ".log", ".txt"}:
            name = "study_record/" + path.name
            copy(path, name)
            extra_study.append(dict(source=str(path), archive_path=name, sha256=sha(path.read_bytes())))
    metadata = [study / "data/extraction_manifest.json"]
    metadata.extend((study / "campaign_v1/source_snapshot").rglob("*.py"))
    metadata.extend((study / "smoke").rglob("*.json"))
    for path in metadata:
        if path.is_file():
            name = "study_record/" + path.relative_to(study).as_posix()
            copy(path, name)
            extra_study.append(dict(source=str(path), archive_path=name, sha256=sha(path.read_bytes())))

    # Byte-exact storage is required for frozen source hashes on Windows.
    (destination / ".gitattributes").write_text("* -text\n*.pdf binary\n*.docx binary\n*.png binary\n*.npz binary\n*.zip binary\n", encoding="utf-8")
    (destination / ".gitignore").write_text("__pycache__/\n*.py[cod]\n.venv/\n.env\n.env.*\n", encoding="utf-8")
    base = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    provenance = dict(closeout_date=DATE, repository="https://github.com/leejinho1118/IoT_project2",
        base_commit=base, archive_branch=BRANCH,
        research_source_commit="faef4d6f3ddf9f243199c7b825457002e62a3f51",
        workspace=str(WS), external_study_root=str(study),
        scope="Preservation and documentation only; no new training or modification of frozen research sources.",
        external_data="Raw CSV datasets, large latent arrays and Python environments remain outside Git. Completed checkpoints and experimental evidence are in the preserved research ZIP.")
    write_json(destination / "PROVENANCE.json", provenance)
    write_json(destination / "ARCHIVE_COVERAGE.json", dict(source_files=coverage, external_study_records=extra_study,
        excluded_counts=dict(excluded), presentation_source_records=len(history_sources), presentation_source_unique_members=len(history_blobs),
        note="Excluded items are generated slide/page renders, duplicate Base64 encodings, interim drafts or QA caches. Python bytecode is not a source artifact."))

    readme = """# 프로젝트 정리 보관본 — 2026-12-14

프로젝트 작업 폴더를 정리하기 전에 수행계획서, 발표 자료의 변경 이력, K-means 원인 분석과 재현 근거를 보존한 보관본입니다. 연구 결과는 2026-11-30 완료본이며 이번 정리에서 새 학습을 수행하지 않았습니다.

## 먼저 읽을 자료

- [연구 보고서 — 17쪽](output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf): 가설, 수학적 관계, 통제 실험, 반례와 교수님 설명문.
- [연구 코드 안내](research/kmeans_causality/READ_ME_FIRST.txt), [연구 상세 메모](research/kmeans_causality/RESEARCH_NOTES.txt).
- [후속 탐지기 구현](research/kmeans_causality/covariance_prototype.py): 전체 공분산 보정과 다중 중심점·정상 반지름 보정.
- [연구 배포 ZIP](output/FedMSE_KMeans_Causality_Research_Package_20261130.zip): 코드, 실험 JSON, 51개 학습의 체크포인트와 그림. 11월 30일 검증한 원본 ZIP의 바이트를 그대로 보존했습니다.

## 보관 구조

| 경로 | 내용 |
|---|---|
| `documents/planning/` | 수행계획서 원본과 일정 수정본 3개 |
| `documents/references/` | 작업 폴더에 있던 서베이 논문 |
| `documents/presentation_history/` | 11월 19~22일 발표 편집 단계의 PDF와 원본 이력 ZIP |
| `output/` | 발표 대본·해설·핵심 이해 문서와 연구 최종 PDF/TXT/ZIP |
| `output/figures/kmeans_causality_20261130/` | 설명·실험 그림 6개, 각각 PNG와 SVG |
| `research/kmeans_causality/` | 코드, 원 브랜치 근거, 수치 집계, 검산·검수 결과 |
| `study_record/` | 원 실험의 완료 상태, 콘솔 로그, 데이터 추출 명세와 고정 소스 사본 |
| `maintenance/` | 이번 보관본 생성·무결성 검증 코드 |

발표 이력 PDF는 편집 과정의 스냅샷입니다. 이를 최종 발표자료로 간주하지 않습니다. 2026-11-30에 대조한 Google Slides는 41장이며 관련 내용은 [당시 텍스트 근거](research/kmeans_causality/evidence/presentation_live_text_20261130.json)에 보관했습니다. 로컬 48장 편집본과 구분해야 합니다.

`source_history_20261214.zip`에는 임시 폴더의 편집 JSON, 요청·계획·검토 자료, 생성 코드와 삽입 자산을 보존했습니다. 바이트가 같은 자료는 한 번만 저장하고 ZIP의 `HISTORY_INDEX.json`에 원래 경로와 보관 멤버를 연결했습니다. PDF에서 다시 만들 수 있는 페이지 렌더, 중복 Base64 사본, Python 캐시와 중간 연구 초안은 커밋에서 제외했습니다. 원 작업 폴더 파일은 이번 수집 과정에서 삭제하지 않았습니다.

## 연구 결론과 범위

- 본 연구 33개 인코더, 클라이언트 지표 5,940개 및 RT-IoT2022 중앙 SAE 보조 학습 18개를 완료했습니다.
- 원 코드에서는 K와 잠재 표준화가 동시에 바뀌었습니다. 같은 인코더·같은 표준화 척도의 K1→K3 비교는 두 학습 방식에서 각각 9/9회 개선됐고, 평균 +0.562 / +0.620 AUC 포인트였습니다.
- 공분산 보정 후에는 K의 추가 이득이 줄었습니다. 단봉 Gaussian에서도 K 이득을 보였으므로 K3 향상만으로 정상 모드가 세 개라고 결론내릴 수 없습니다.
- 후속 공분산 후보의 전체 재적합 회전 대조 1,200개에서 최대 상대 점수 오차는 3.96e-14였습니다. 반지름 보정은 탐지율과 오탐률을 함께 올릴 수 있습니다.
- 반복 모델·클라이언트는 서로 독립된 통계 표본이 아닙니다. 보조 자료는 연합학습 재현이나 미사용 외부 확증 자료로 주장하지 않습니다.

## 빠른 검증

이 보관 폴더를 현재 디렉터리로 두고 실행합니다.

```powershell
python maintenance/verify_archive.py
```

표준 라이브러리만 사용해 파일 해시, 두 ZIP의 CRC, 연구 ZIP 내부의 1,385개 명세, 33/18개 완료 학습 수, 최종 PDF·그림과 고정 소스 해시를 확인합니다. `.gitattributes`는 Windows의 자동 줄바꿈 변환으로 고정 소스 해시가 바뀌지 않도록 설정했습니다.

NumPy가 설치된 환경에서는 아래로 원 브랜치 수치와 280개 합성 적합을 다시 계산할 수 있습니다. 기존 완료 기록을 그대로 보존하려면 보관본의 복사본에서 실행합니다.

```powershell
cd research/kmeans_causality
python analyze.py
```

전체 GPU 학습은 원 데이터와 잠재 배열이 필요합니다. `study_record/finalization_status.json`과 연구 코드 안내의 로컬 경로는 원 연구 컴퓨터의 경로입니다. 실제 데이터·잠재 배열·가상환경은 `C:/Users/dlwls/LocalProjects/fedmse_kmeans_20261130` 및 기존 `fedmse` 작업 폴더에 별도 보관돼 있으며, 이 보관본이나 ZIP만으로 전체 학습을 즉시 재실행할 수 있다고 주장하지 않습니다.

## 출처와 무결성

- 기존 프로젝트 저장소: `https://github.com/leejinho1118/IoT_project2`
- 보관 브랜치: `archive/project-closeout-2026-12-14`
- K-means 분석에 사용한 원 브랜치 커밋: `faef4d6f3ddf9f243199c7b825457002e62a3f51`
- [전체 보관 파일 해시](ARCHIVE_MANIFEST.json), [원본 파일별 보존/제외 목록](ARCHIVE_COVERAGE.json), [출처와 기준 커밋](PROVENANCE.json).

고정 연구 소스를 수정한 새 실험은 별도 버전과 새 실험 폴더를 사용해야 합니다. 이 보관본의 스냅샷과 기존 재학습 연구(`retraining_improvement/`)는 별도 연구 기록입니다.
"""
    (destination / "README.md").write_text(readme, encoding="utf-8")
    entries = []
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            if path.suffix in TEXT:
                inspect_secret(data, path.relative_to(destination).as_posix())
            entries.append(dict(path=path.relative_to(destination).as_posix(), bytes=len(data), sha256=sha(data)))
    # Scan the sealed research package as well; no secret values are printed.
    with zipfile.ZipFile(destination / "output/FedMSE_KMeans_Causality_Research_Package_20261130.zip") as archive:
        for name in archive.namelist():
            if Path(name).suffix in TEXT:
                inspect_secret(archive.read(name), "research ZIP: " + name)
    write_json(destination / "ARCHIVE_MANIFEST.json", dict(version=1, date=DATE, files=entries,
        secret_scan="No matches for private-key material, supported API-token patterns, AWS access IDs or literal assigned secrets in archived text and research ZIP text members."))
    print(json.dumps(dict(destination=str(destination), files=len(entries), bytes=sum(e["bytes"] for e in entries),
        source_files_inventoried=len(coverage), presentation_source_members=len(history_sources), excluded=dict(excluded)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", type=Path, default=WS / "archive_ready/2026-12-14")
    parser.add_argument("--study", type=Path, default=Path(r"C:\Users\dlwls\LocalProjects\fedmse_kmeans_20261130"))
    parser.add_argument("--repository", type=Path, default=Path(r"C:\Users\dlwls\LocalProjects\IoT_project2"))
    args = parser.parse_args()
    main(args.destination, args.study, args.repository)
