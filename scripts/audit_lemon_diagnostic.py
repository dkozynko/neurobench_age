"""Verify the local C2 inputs for the LEMON-only diagnostic. No signal downloads."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from resting_eeg_lemon import DEMOGRAPHICS_SHA, MANIFEST_SHA
from run_resting_eeg_c2 import ROOT, load_cohort, target_split


OLD_METRICS = ROOT / "docs/research/resting_eeg/pilot/metrics.json"
OUTPUT = ROOT / "docs/research/resting_eeg/pilot_c2_lemon_diagnostic"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keyed_rows(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = {row[key]: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError(f"{path.name}: duplicate {key}")
    return mapping


def prepare(work):
    """Return original-order ids, pre-reference covs, F=1 labels, original bins and C2 roles."""
    work = Path(work)
    if file_hash(work / "manifest.json") != MANIFEST_SHA or file_hash(work / "original.csv") != DEMOGRAPHICS_SHA:
        raise ValueError("LEMON manifest or MPI demographic table differs from C2")
    manifest = json.loads((work / "manifest.json").read_text())
    signals = [r for r in manifest if r["path"].endswith("_task-resting_eeg.eeg")]
    bids_ids = [r["path"].split("/")[0] for r in signals]
    ledger = keyed_rows(work / "ledger.csv", "id")
    labels = keyed_rows(work / "labels.csv", "id")
    mpi = keyed_rows(work / "original.csv", "ID")
    if (len(set(bids_ids)) != len(signals) or len({r["checksum"] for r in signals}) != len(signals)
            or set(bids_ids) != set(ledger) or set(labels) != set(ledger)):
        raise ValueError("manifest, QC ledger and label roster do not identify the same unique recordings")
    for sid, row in labels.items():
        original = mpi[sid]
        sex = {"1": "F", "2": "M"}[original["Gender_ 1=female_2=male"]]
        if (row["sex"], row["age"]) != (sex, original["Age"]):
            raise ValueError("demographic fields disagree with the original MPI table")

    ids, hashes, covs = load_cohort(work / "cohort.npz")
    included = sorted(sid for sid, row in ledger.items() if row["status"] == "included")
    if ids.tolist() != included:
        raise ValueError("matrix rows differ from the ordered QC-passing roster")
    audit = json.loads((work / "audit.json").read_text())
    feature_sha = file_hash(Path(__file__).with_name("resting_eeg_features.py"))
    if feature_sha != audit["feature_code_sha256"] or len(ids) != audit["status_counts"]["included"]:
        raise ValueError("feature source or count differs from the original extraction")
    cache = work / "features" / feature_sha
    matrix_hashes = set()
    for sid, signal_hash, matrix in zip(ids, hashes, covs, strict=True):
        row = ledger[sid]
        with np.load(cache / f"{sid}.npz", allow_pickle=False) as entries:
            record = json.loads(str(entries["record"]))
            if not np.array_equal(entries["cov"], matrix):
                raise ValueError("pooled matrix differs from the individual pre-reference covariance")
        if (record["id"] != sid or record["status"] != "included"
                or record["n_good"] != int(row["n_good"]) or record["n_good"] not in (2, 3)
                or not signal_hash == row["signal_hash"] == record["signal_hash"]):
            raise ValueError("inconsistent participant, QC or signal fingerprint across caches")
        matrix_hashes.add(hashlib.sha256(matrix.astype("<f8").tobytes()).hexdigest())
    if len(matrix_hashes) != len(ids):
        raise ValueError("duplicate matrix content across participant IDs")

    old = json.loads(OLD_METRICS.read_text())
    calibration, test = target_split(ids)
    roles = np.full(len(ids), "LEMON_calibration")
    roles[test] = "LEMON_test"
    for role, indices in (("LEMON_calibration", calibration), ("LEMON_test", test)):
        digest = hashlib.sha256("\n".join(sorted(ids[indices])).encode()).hexdigest()
        if digest != old["role_id_sha256"][role] or len(indices) != old["independent_people"][role]:
            raise ValueError(f"{role}: membership disagrees with the original C2")
    y = np.array([int(labels[sid]["sex"] == "F") for sid in ids])
    age = np.array([labels[sid]["age"] for sid in ids])
    return ids, covs, y, age, roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("/private/tmp/resting_eeg_c2/lemon"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    ids, _, y, age, _ = prepare(args.work)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "age_by_sex.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["age_category", "F", "M", "total"])
        for group in sorted(set(age), key=lambda value: int(value.split("-")[0])):
            subset = y[age == group]
            writer.writerow([group, int(subset.sum()), len(subset) - int(subset.sum()), len(subset)])
    print(f"{len(ids)} verified people, {int(y.sum())} F, {len(y) - int(y.sum())} M")


if __name__ == "__main__":
    main()
