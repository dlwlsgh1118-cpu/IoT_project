"""Extract only the prepared 10-client corpora from the existing split ZIP.

Original archives are read-only. ZIP CRCs are checked by zipfile.read().
ZipInfo offsets are rebased for each disk; extraction is restricted to known
Client-N/{normal,abnormal,test_normal}/data.csv files in a temporary directory.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import zipfile

def prepare(destination):
    source = Path(r"C:\Users\dlwls\LocalProjects\fedmse\Data")
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "extraction_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    merged = destination / "prepared_combined.zip"
    first = source / "Prepared_dataset.z01"
    second = source / "Prepared_dataset.zip"
    if not merged.exists():
        with merged.open("wb") as output:
            for part in [first, second]:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, output, 1024*1024)
    records = []
    with zipfile.ZipFile(merged) as archive:
        for entry in archive.infolist():
            if entry.volume == 0:
                entry.header_offset -= first.stat().st_size
            elif entry.volume != 1:
                raise ValueError("Unexpected volume number")
        end = archive.start_dir
        for entry in sorted(archive.infolist(), key=lambda e:e.header_offset, reverse=True):
            entry._end_offset = end
            end = entry.header_offset
        pattern = re.compile(r"Scenarios_dataset/Scenarios_dataset/(IID-10-Client_Data|noniid-10-Client_Data)/(Client-\d+)/(normal|abnormal|test_normal)/data\.csv$")
        for entry in archive.infolist():
            match = pattern.fullmatch(entry.filename)
            if not match:
                continue
            domain, client, role = match.groups()
            target = destination / domain / client / role / "data.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            data = archive.read(entry)
            target.write_bytes(data)
            records.append({"path": str(target.relative_to(destination)), "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest(), "zip_crc": entry.CRC})
    if len(records) != 60:
        raise ValueError(f"Expected 60 CSVs, got {len(records)}")
    result = {"archives": [str(first), str(second)], "files": records, "zip_crc_checked": True}
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--destination", required=True, type=Path)
    a = p.parse_args(); r = prepare(a.destination)
    print(json.dumps({"files": len(r["files"]), "destination": str(a.destination)}, indent=2))
