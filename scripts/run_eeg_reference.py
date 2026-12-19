"""EEGMMIDB reference pilot 1.0: freeze paired covariances before a single evaluation."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt

import eeg_reference_audit as audit
from download_eeg_reference import OUT, ROOT, TOTAL, WORK, manifest, sha, utc, write_json

SOS = butter(4, [1, 30], btype="bandpass", fs=160, output="sos")
LENGTH = 7680
CACHE = WORK / "eligible.npz"
CONTROLS = ROOT / "tests/test_eeg_reference_controls.py"
FROZEN = [OUT / name for name in ("protocol.md", "split.json", "acquisition.json", "qc.csv", "controls.txt")]
FROZEN += [Path(audit.__file__), Path(__file__), ROOT / "scripts/download_eeg_reference.py", CONTROLS, CACHE]


def read_edf(path):
    """Decode 16-bit continuous EDF+, using annotation timekeeping only."""
    data = path.read_bytes()
    offset = int(data[184:192])
    nrec, duration, count = int(data[236:244]), float(data[244:252]), int(data[252:256])
    if data[:8].strip() != b"0" or offset != 256 * (count + 1):
        raise RuntimeError(f"Corrupt EDF header: {path.name}")
    if data[192:197] != b"EDF+C" or duration <= 0 or nrec * duration < 60:
        raise ValueError("not_continuous_60s")

    # EDF stores one array per field, in file channel order.
    pos = 256
    fields = []
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        fields.append([data[i:i + width].decode("latin1").strip()
                       for i in range(pos, pos + count * width, width)])
        pos += count * width
    names, _, units, pmin, pmax, dmin, dmax, _, ns, _ = fields
    names = [name.rstrip(". ").casefold() for name in names]
    wanted = [label.casefold() for label in audit.CHANNELS]
    if sorted(names) != sorted(wanted + ["edf annotations"]):
        raise ValueError("invalid_64_channel_map")
    order = [names.index(name) for name in wanted]
    ann = names.index("edf annotations")
    samples = np.array(ns, dtype=int)
    if not np.all(samples[order] == 160 * duration):
        raise ValueError("invalid_EEG_rate")
    if len(data) - offset != 2 * nrec * sum(samples):
        raise RuntimeError(f"EDF record length mismatch: {path.name}")
    blocks = np.frombuffer(data, dtype="<i2", offset=offset).reshape(nrec, -1)
    edges = np.r_[0, samples.cumsum()]
    timing = blocks[:, edges[ann]:edges[ann + 1]]
    onsets = []
    for row in timing:
        onset, sep, _ = row.tobytes().partition(b"\x14\x14\x00")
        if not sep:
            raise ValueError("missing_timekeeping")
        onsets.append(float(onset))
    if not np.allclose(np.diff(onsets), duration, rtol=0, atol=1e-9):
        raise ValueError("discontinuous_records")

    scales = {"uV": 1., "µV": 1., "mV": 1e3, "V": 1e6}
    signals = np.empty((64, nrec * samples[order[0]]), dtype=np.float64)
    for k, i in enumerate(order):
        lo, hi = float(pmin[i]), float(pmax[i])
        dl, dh = int(dmin[i]), int(dmax[i])
        if (units[i] not in scales or not np.isfinite([lo, hi]).all() or hi == lo
                or not -32768 <= dl < dh <= 32767):
            raise ValueError("invalid_calibration")
        digital = blocks[:, edges[i]:edges[i + 1]].reshape(-1).astype(np.float64)
        signals[k] = ((digital - dl) * ((hi - lo) / (dh - dl)) + lo) * scales[units[i]]
    if not np.isfinite(signals).all():
        raise ValueError("nonfinite_signal")
    return signals, {
        "eeg_channels": len(order), "rate_hz": 160, "units": "uV", "n_samples": signals.shape[1],
        "continuous_seconds": nrec * duration, "reordered": order != sorted(order),
        "crop_start": (signals.shape[1] - LENGTH) // 2,
    }


def preprocess(signals):
    start = (signals.shape[1] - LENGTH) // 2
    raw = signals[:, start:start + LENGTH]
    x = sosfiltfilt(SOS, signals, axis=1)[:, start:start + LENGTH]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite_filtered")
    if np.any(np.ptp(raw, axis=1) == 0) or np.any(np.ptp(x, axis=1) == 0):
        raise ValueError("constant_channel")
    return x - x.mean(axis=1, keepdims=True)


def covariance(x):
    s = x @ x.T / LENGTH
    return (s + s.T) / 2


def prepare():
    start = time.perf_counter()
    started = utc()
    split = json.loads((OUT / "split.json").read_text())
    acquisition = json.loads((OUT / "acquisition.json").read_text())
    if (acquisition["split_sha256"] != sha(OUT / "split.json")
            or split["protocol_sha256"] != sha(OUT / "protocol.md")
            or split["audit_sha256"] != sha(Path(audit.__file__))
            or split["train_ids"] != list(audit.TRAIN) or split["test_ids"] != list(audit.TEST)
            or split["versions"] != {"python": platform.python_version(), "numpy": np.__version__,
                                     "scipy": scipy.__version__, "platform": platform.platform()}
            or any(sha(WORK / name) != digest for name, digest in split["metadata_sha256"].items())):
        raise RuntimeError("Frozen protocol, source, versions or roles differ")

    if not __debug__:
        raise RuntimeError("Synthetic checks require enabled Python assertions")
    with (OUT / "controls.txt").open("x") as log:
        for args in ([audit.__file__], ["-m", "pytest", "-q", str(CONTROLS)]):
            subprocess.run([sys.executable, *args], cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    checked = utc()
    rows, eligible, seen = [], {}, {}
    files = manifest()
    for sid in audit.IDS:
        matrices = []
        for run, condition in (("R01", "EO"), ("R02", "EC")):
            name = f"{sid}/{sid}{run}.edf"
            path = WORK / name
            if sha(path) != files[name]:
                raise RuntimeError(f"File checksum mismatch: {name}")
            row = {"id": sid, "role": "TRAIN" if sid in audit.TRAIN else "TEST", "run": run,
                   "condition": condition, "path": name, "bytes": path.stat().st_size,
                   "edf_sha256": files[name], "run_qc": "pass", "reason": ""}
            try:
                raw, info = read_edf(path)
                row.update(info)
                pos = info["crop_start"]
                for key, array in (("signal", raw), ("central", raw[:, pos:pos + LENGTH])):
                    digest = hashlib.sha256(array.astype("<f8", copy=False).tobytes()).hexdigest()
                    row[key + "_sha256"] = digest
                    owner = seen.setdefault((key, digest), sid)
                    if owner != sid:
                        raise RuntimeError(f"Cross-person duplicate {key}: {owner}, {sid}")
                x = preprocess(raw)
                s = covariance(x)
                energy = np.einsum("ab,ba->", audit.T.T @ audit.T, s)
                if not np.isfinite(s).all() or not np.isfinite(energy):
                    raise ValueError("nonfinite_covariance")
                if energy <= 0 or not np.any(x[audit.H] != x[audit.H[0]]):
                    raise ValueError("zero_target_energy")
                row["target_energy"] = energy
                matrices.append(s)
            except ValueError as exc:
                row.update(run_qc="exclude", reason=str(exc))
            rows.append(row)
        if len(matrices) == 2:
            eligible[sid] = np.stack(matrices)
        reasons = [r["run"] + "/" + r["reason"] for r in rows[-2:] if r["reason"]]
        for row in rows[-2:]:
            row.update(pair_eligible=sid in eligible, pair_reason=" | ".join(reasons))

    if sum(r["bytes"] for r in rows) != TOTAL:
        raise RuntimeError("EDF byte count mismatch")
    with (OUT / "qc.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with CACHE.open("xb") as stream:
        np.savez(stream, **eligible)
    write_json(OUT / "freeze.json", {
        "started_utc": started, "controls_passed_utc": checked, "frozen_utc": utc(),
        "elapsed_seconds": time.perf_counter() - start, "verified_edfs": len(rows),
        "train_ids": [s for s in audit.TRAIN if s in eligible],
        "test_ids": [s for s in audit.TEST if s in eligible],
        "excluded_pairs": {r["id"]: r["pair_reason"] for r in rows if not r["pair_eligible"]},
        "cross_person_duplicates": 0, "sha256": {str(p.relative_to(ROOT)): sha(p) for p in FROZEN},
    })
    print(len(rows), "runs checked,", len(eligible), "pairs frozen. No evaluation in prepare.")


def evaluate_once():
    freeze = json.loads((OUT / "freeze.json").read_text())
    if freeze["sha256"] != {str(p.relative_to(ROOT)): sha(p) for p in FROZEN}:
        raise RuntimeError("Frozen inputs changed")
    with np.load(CACHE, allow_pickle=False) as arrays:
        eligible = {sid: arrays[sid] for sid in arrays.files}
    if (sorted(eligible) != sorted(freeze["train_ids"] + freeze["test_ids"])
            or any(s.shape != (2, 64, 64) for s in eligible.values())):
        raise RuntimeError("Frozen membership or dimensions changed")
    with (OUT / "results.json").open("x") as stream:
        started = utc()
        start = time.perf_counter()
        result = audit.evaluate(eligible)
        result["evaluation_seconds"] = time.perf_counter() - start
        result.update(evaluation_started_utc=started, finished_utc=utc(), freeze_sha256=sha(OUT / "freeze.json"),
                      risk_rows=["F", "X"], risk_columns=["A", "B", "C"],
                      gap_order=["A_F-B_F", "B_F-C_F", "A_X-C_X", "C_X-B_X"],
                      bootstrap_draws=audit.N_BOOT, bootstrap_seed=20261220, tail=audit.TAIL)
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        evaluate_once()
