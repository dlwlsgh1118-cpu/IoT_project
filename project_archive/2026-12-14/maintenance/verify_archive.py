"""Verify a project closeout using only the Python standard library."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(root):
    root = root.resolve()
    manifest = json.loads((root / "ARCHIVE_MANIFEST.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or unsafe archive member: {entry['path']}")
        if digest(path.read_bytes()) != entry["sha256"]:
            raise ValueError(f"File checksum mismatch: {entry['path']}")

    package = root / "output/FedMSE_KMeans_Causality_Research_Package_20261130.zip"
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None, "Research ZIP CRC mismatch"
        names = archive.namelist()
        assert len(names) == len(set(names)), "Duplicate research ZIP members"
        members = json.loads(archive.read("package_manifest.json"))
        for entry in members:
            assert digest(archive.read(entry["path"])) == entry["sha256"], entry["path"]
        results_prefix = "research/kmeans_causality/results/"
        real = json.loads(archive.read(results_prefix + "real_summary.json"))
        external = json.loads(archive.read(results_prefix + "external_summary.json"))
        checked = json.loads(archive.read(results_prefix + "verification.json"))
        review = json.loads(archive.read(results_prefix + "visual_review.json"))
        assert real["completed_jobs"] == checked["completed_models_checked"] == 33
        assert real["client_metric_records"] == 5940
        assert external["completed_models"] == 18
        assert len(review["pages_reviewed"]) == 17
        report = root / "output/pdf/FedMSE_KMeans_Causality_Research_20261130.pdf"
        assert digest(report.read_bytes()) == review["pdf_sha256"]
        for figure in review["figures_reviewed"]:
            path = root / "output/figures/kmeans_causality_20261130" / figure["name"]
            assert digest(path.read_bytes()) == figure["sha256"]
        frozen = json.loads(archive.read("experiments/campaign_v1/protocol_frozen.json"))
        source = root / "research/kmeans_causality"
        assert digest((source / "run_real_campaign.py").read_bytes()) == frozen["campaign_sha256"]
        assert digest((source / "evidence/branch/FedMSE/src/Model/Shrink_Autoencoder.py").read_bytes()) == frozen["source_sha256"]
        for name in ["run_real_campaign.py", "analyze.py"]:
            assert (source / name).read_bytes() == archive.read("research/kmeans_causality/" + name)
        assert sum(n.startswith("experiments/campaign_v1/job_") and n.endswith("/complete.json") for n in names) == 33

    history = root / "documents/presentation_history/source_history_20261214.zip"
    with zipfile.ZipFile(history) as archive:
        assert archive.testzip() is None, "Presentation ZIP CRC mismatch"
        assert len(archive.namelist()) == len(set(archive.namelist()))
        coverage = json.loads((root / "ARCHIVE_COVERAGE.json").read_text(encoding="utf-8"))
        embedded = [entry for entry in coverage["source_files"] if entry.get("storage") == "presentation_source_zip"]
        for entry in embedded:
            assert digest(archive.read(entry["member"])) == entry["sha256"], entry["source"]
    result = dict(archive_files_checked=len(manifest["files"]), research_zip_members_checked=len(members),
                  main_models=33, external_models=18, client_metric_records=5940,
                  presentation_source_members_checked=len(embedded), frozen_sources_unchanged=True,
                  reviewed_pdf_and_figures_unchanged=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root)
