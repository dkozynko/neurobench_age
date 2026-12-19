"""Fetch only the 218 baseline EDFs listed by PhysioNet, freezing roles before QC."""

import hashlib
import json
import platform
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import scipy

import eeg_reference_audit as audit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/research/resting_eeg/pilot_reference_v1"
WORK = ROOT / "data/eeg_reference_v1"
BASE = "https://physionet.org/files/eegmmidb/1.0.0/"
SUMS = "SHA256SUMS.txt"
MAP = "64_channel_sharbrough.png"
TOTAL = 278_050_848


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def fetch(name, expected):
    path = WORK / name
    if not path.exists():
        with urlopen(BASE + name, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Download checksum mismatch: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if sha(path) != expected:
        raise ValueError(f"Cached checksum mismatch: {name}")
    return path.stat().st_size


def manifest():
    rows = [line.split(maxsplit=1) for line in (WORK / SUMS).read_text().splitlines()]
    sums = {name: digest for digest, name in rows}
    if len(sums) != len(rows) or any(sha(WORK / k) != sums[k] for k in ("RECORDS", MAP)):
        raise ValueError("Duplicate manifest key or inconsistent PhysioNet metadata")
    selected = [s for s in (WORK / "RECORDS").read_text().splitlines() if s.endswith(("R01.edf", "R02.edf"))]
    expected = [f"{sid}/{sid}R0{k}.edf" for sid in audit.IDS for k in (1, 2)]
    if sorted(selected) != expected or len(expected) != 218:
        raise ValueError("RECORDS must identify exactly one EO/EC pair per ID")
    files = {name: sums[name] for name in expected}
    if len(set(files.values())) != len(files) or not all(re.fullmatch("[0-9a-f]{64}", s) for s in files.values()):
        raise ValueError("Repeated or invalid EDF digest")
    return files


def main():
    start = time.perf_counter()
    started = utc()
    WORK.mkdir(parents=True, exist_ok=True)
    fetch(SUMS, "7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208")
    sums = {name: digest for digest, name in (line.split(maxsplit=1) for line in (WORK / SUMS).read_text().splitlines())}
    for name in ("RECORDS", MAP):
        fetch(name, sums[name])
    files = manifest()
    if (len(audit.TRAIN) != 36 or len(audit.TEST) != 73
            or sorted(audit.TRAIN + audit.TEST) != list(audit.IDS)):
        raise ValueError("Invalid train/test assignment")
    split = {
        "train_ids": list(audit.TRAIN), "test_ids": list(audit.TEST), "split_seed": 20261219,
        "channel_order": list(audit.CHANNELS), "run_order": ["R01_EO", "R02_EC"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "platform": platform.platform()},
        "source": BASE, "expected_edfs": len(files), "expected_edf_bytes": TOTAL,
        "metadata_sha256": {name: sha(WORK / name) for name in (SUMS, "RECORDS", MAP)},
        "protocol_sha256": sha(OUT / "protocol.md"), "audit_sha256": sha(Path(audit.__file__)),
    }
    split_path = OUT / "split.json"
    if split_path.exists():
        if json.loads(split_path.read_text()) != split:
            raise ValueError("Existing split or environment differs")
    else:
        write_json(split_path, split)
    print("Fixed 36/73 split and verified metadata. Fetching R01/R02 only.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sizes = list(pool.map(fetch, files, files.values()))
    if sum(sizes) != TOTAL:
        raise ValueError("Unexpected EDF byte total")
    write_json(OUT / "acquisition.json", {
        "started_utc": started, "finished_utc": utc(), "elapsed_seconds": time.perf_counter() - start,
        "split_sha256": sha(split_path), "edf_files_verified": len(sizes), "edf_bytes": sum(sizes),
        "metadata_bytes": {k: (WORK / k).stat().st_size for k in (SUMS, "RECORDS", MAP)},
        "downloader_sha256": sha(Path(__file__)),
    })
    print(len(sizes), "verified EDFs,", sum(sizes), "bytes")


if __name__ == "__main__":
    main()
