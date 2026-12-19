"""Compare HBN and LEMON F-minus-M contrasts in the original HBN coordinates."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from run_resting_eeg_c2 import ROOT, label_subset, load_cohort, tangent, target_split


RESEARCH = ROOT / "docs/research/resting_eeg"
OUTPUT = RESEARCH / "pilot_c2_directions"
LEMON_MANIFEST = RESEARCH / "pilot_c2_lemon_diagnostic/participant_manifest.csv"
EXPECTED = {
    "hbn/cohort.npz": "418d3c50ab05e6bf8972f307696234aff5ccccb79accb74c691590f7155bd078",
    "lemon/cohort.npz": "89cd6077367dfcc41ea4b01072fa844302ad1f85f532f4adcbcdbe370323cd97",
    "participant_manifest.csv": "dc9c44b4043367862219a7e2535e1c0f54cb6e69f9481e8271af09edf6a4cb6c",
}
SEED = 20261219
REPEATS = 5000


def load_groups(work):
    files = {name: work / name for name in ("hbn/cohort.npz", "lemon/cohort.npz", "hbn/labels.csv")}
    files["participant_manifest.csv"] = LEMON_MANIFEST
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing C2 inputs: " + ", ".join(missing))
    digests = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    for name, expected in EXPECTED.items():
        if digests[name] != expected:
            raise ValueError(f"{name} differs from the original C2 input")

    h_ids, h_hashes, hbn = load_cohort(files["hbn/cohort.npz"])
    l_ids, l_hashes, lemon = load_cohort(files["lemon/cohort.npz"])
    if set(h_ids) & set(l_ids) or set(h_hashes) & set(l_hashes):
        raise ValueError("ID or signal overlap across cohorts")
    old = json.loads((RESEARCH / "pilot/metrics.json").read_text())
    cal, test = target_split(l_ids)
    for role, ids in (("HBN_source", h_ids), ("LEMON_calibration", l_ids[cal]), ("LEMON_test", l_ids[test])):
        if hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() != old["role_id_sha256"][role]:
            raise ValueError(f"C2 membership mismatch for {role}")

    h_y, _ = label_subset(files["hbn/labels.csv"], h_ids, target=False)
    with LEMON_MANIFEST.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    labels = {row["participant_id"]: row["true_label"] for row in rows}
    if len(labels) != len(rows) or set(labels) != set(l_ids) or set(labels.values()) != {"F", "M"}:
        raise ValueError("Invalid LEMON label join")
    l_y = np.array([labels[i] == "F" for i in l_ids])
    groups = hbn[h_y == 1], hbn[h_y == 0], lemon[l_y], lemon[~l_y]
    if tuple(map(len, groups)) != (51, 112, 79, 134):
        raise ValueError("F/M counts disagree with C2")
    return groups, digests


def compare(groups):
    hbn = np.concatenate(groups[:2])
    reference = hbn.mean(axis=0)
    source = tangent(hbn, reference)
    scaler = StandardScaler().fit(source)
    target = tangent(np.concatenate(groups[2:]), reference)
    scaled = scaler.transform(np.concatenate((source, target)))
    boundaries = np.cumsum([len(group) for group in groups[:-1]])
    means = np.array([rows.mean(axis=0) for rows in np.split(scaled, boundaries)])
    contrasts = means[::2] - means[1::2]
    norms = np.linalg.norm(contrasts, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero-length F-minus-M contrast has no direction")
    cosine = np.dot(*contrasts) / np.prod(norms)
    return float(np.clip(cosine, -1, 1)), means, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Local C2 cache with hbn/ and lemon/")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    try:
        groups, digests = load_groups(args.work)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    cosine, means, contrasts = compare(groups)
    rng = np.random.default_rng(SEED)
    samples = np.empty(REPEATS)
    for i in range(REPEATS):
        draw = [group[rng.integers(len(group), size=len(group))] for group in groups]
        samples[i] = compare(draw)[0]
    low, high = np.quantile(samples, [0.025, 0.975], method="linear")

    metrics = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": hashlib.sha256((OUTPUT / "protocol.md").read_bytes()).hexdigest(),
        "input_sha256": digests,
        "people": dict(zip(("HBN_F", "HBN_M", "LEMON_F", "LEMON_M"), map(len, groups))),
        "coordinates": "C2 tangent and StandardScaler, both fitted on HBN only",
        "contrast": "F minus M",
        "cosine": cosine,
        "angle_degrees": float(np.degrees(np.arccos(cosine))),
        "norms_HBN_LEMON": np.linalg.norm(contrasts, axis=1).tolist(),
        "bootstrap": {"seed": SEED, "repeats": REPEATS, "cosine_p025": low, "cosine_p975": high},
    }
    with (OUTPUT / "directions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["helmert_i", "helmert_j", "HBN_F", "HBN_M", "LEMON_F", "LEMON_M",
                         "HBN_F_minus_M", "LEMON_F_minus_M"])
        for k, (i, j) in enumerate(zip(*np.triu_indices(7))):
            writer.writerow([i + 1, j + 1, *means[:, k], *contrasts[:, k]])
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
