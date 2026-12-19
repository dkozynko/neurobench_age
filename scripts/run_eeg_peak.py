"""20261219-peak d02. EC peak agreement for interleaved vs contiguous windows."""
import csv
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy
from scipy.signal.windows import hann

from download_eeg_reference import ROOT, sha, utc, write_json
from eeg_reference_audit import IDS
from run_eeg_alpha import decode

CYCLE = ROOT / "research/cycles/20261219-peak"
DATA = ROOT / "data/20261219-peak"
REPORT = CYCLE / "runs/d02"
LOCAL = DATA / "d02"
SPEC = "243a1e11731a1dc72642ca23ce26852668eb0d5e103897968041a6c8ad1ff278"
SPLIT = "4396e213f60739f67a3cabcc7a26641014fadcd6bde18b6049ce65113186524a"
PHASE_SEED, BOOT_SEED = 2026121904, 2026121905
SURROGATES, DRAWS = 399, 9999
HALVES = ("odd", "even", "first", "last")
COLUMNS = ("A", "B", "delta", "C")


def spectra(x, fs):
    """Unscaled squared Fourier magnitudes, shape (..., channel, window, bin)."""
    if x.shape[-2:] != (2, 48 * fs):
        raise ValueError("incomplete_crop")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite_signal")
    w = x.reshape(*x.shape[:-1], 12, 4 * fs)
    if np.any(np.ptp(w, axis=-1) == 0):
        raise ValueError("constant_window")
    tapered = (w - w.mean(axis=-1, keepdims=True)) * hann(4 * fs, sym=False)
    return abs(np.fft.rfft(tapered)[..., 28:53]) ** 2


def peak_hz(power):
    halves = np.stack([power[..., part, :].sum(axis=-2) for part in
                       (slice(None, None, 2), slice(1, None, 2), slice(6), slice(6, None))], axis=-2)
    denom = halves.sum(axis=-1, keepdims=True)
    if not np.isfinite(denom).all():
        raise ValueError("nonfinite_signal")
    if np.any(denom == 0):
        raise ValueError("zero_denominator")
    return 7 + (halves / denom).mean(axis=-3).argmax(axis=-1) / 4


def agreement(peaks):
    return (abs(peaks[..., ::2] - peaks[..., 1::2]) <= 0.25).astype(int)


def random_phases(x, rng, count):
    z = np.fft.rfft(x)
    angles = rng.uniform(0, 2 * np.pi, size=(count, z.shape[-1] - 2))
    out = np.broadcast_to(z, (count, *z.shape)).copy()
    out[..., 1:-1] *= np.exp(1j * angles[:, None, :])
    return np.fft.irfft(out, n=x.shape[-1])


def surrogate_delta(x, fs, index):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([PHASE_SEED, 0, index])))
    deltas = np.empty(SURROGATES, dtype=int)
    # Batches limit memory while consuming the stream in row-major order.
    for i in range(0, SURROGATES, 57):
        batch = deltas[i:i + 57]
        surrogate = random_phases(x, rng, len(batch))
        a, b = agreement(peak_hz(spectra(surrogate, fs))).T
        batch[:] = a - b
    return deltas


def criterion(n, stats, mc_se):
    return bool(n >= 2 and all(stats[k]["lower"] < stats[k]["upper"] and stats[k]["loo_min"] > 0
                               for k in ("delta", "C"))
                and stats["delta"]["lower"] > 0 and stats["C"]["lower"] > 1.96 * mc_se)


def summarize(peaks, null, seed):
    n = len(peaks)
    a, b = agreement(peaks).T
    pairs = {f"A{i}_B{j}": int(((a == i) & (b == j)).sum()) for i in (0, 1) for j in (0, 1)}
    edges = {str(f): dict(zip(HALVES, (peaks == f).sum(axis=0).tolist())) for f in (7, 13)}
    summary = dict(n=n, pairs=pairs, edge_counts=edges,
                   people_with_edge=int(np.isin(peaks, (7, 13)).any(axis=1).sum()))
    if not n:
        return dict(summary, criterion_met=False), None
    delta = a - b
    # Keep C in integer units of 1/399 through summation so exact zeros remain zeros.
    values = np.column_stack((a, b, delta, delta * SURROGATES - null.sum(axis=1)))
    scale = np.array([1, 1, 1, SURROGATES])
    means = values.sum(axis=0) / (n * scale)
    mc_se = np.sqrt(null.var(axis=1, ddof=1).sum() / SURROGATES) / n
    stats = {k: dict(mean=v) for k, v in zip(COLUMNS, means)}
    summary.update(statistics=stats, mc_se=mc_se, threshold_C=1.96 * mc_se)
    if n < 2:
        return dict(summary, criterion_met=False), None
    rng = np.random.Generator(np.random.PCG64(seed))
    ix = rng.integers(0, n, size=(DRAWS, n))
    draws = values[ix].sum(axis=1) / (n * scale)
    low, high = np.quantile(draws, (0.025, 0.975), axis=0, method="linear")
    loo = (values.sum(axis=0) - values) / ((n - 1) * scale)
    for j, k in enumerate(COLUMNS):
        stats[k].update(lower=low[j], upper=high[j], loo_min=loo[:, j].min(), loo_max=loo[:, j].max())
    return dict(summary, criterion_met=criterion(n, stats, mc_se)), draws


def check_rows(rows, split):
    actual = [(r["id"], r["path"], r["run"], r["condition"]) for r in rows]
    if actual != [(s, f"{s}/{s}R02.edf", "R02", "EC") for s in IDS]:
        raise RuntimeError("D allowlist mismatch")
    if (split["exact_ID_overlap"] or split["exact_duplicate_EDF_hashes"]
            or len({r["edf_sha256"] for r in rows}) != len(rows)
            or sum(int(r["bytes"]) for r in rows) != split["manifests"]["D"]["full_bytes"]):
        raise RuntimeError("Overlap, digest collision or inconsistent sizes")


def manifest():
    summary = CYCLE / "runs/m02/summary.json"
    if sha(CYCLE / "log.md") != SPEC or sha(summary) != SPLIT:
        raise RuntimeError("Specification or allocation changed")
    split = json.loads(summary.read_text())
    d = DATA / "m02/D.csv"
    if sha(d) != split["manifests"]["D"]["sha256"]:
        raise RuntimeError("D manifest hash mismatch")
    with d.open() as f:
        rows = list(csv.DictReader(f))
    check_rows(rows, split)
    return rows


def evaluate(rows, execution):
    seen, valid, surrogate_rows = {}, [], []
    exclusions = Counter()
    with (LOCAL / "access.jsonl").open("x", buffering=1) as log, (LOCAL / "units.jsonl").open("x", buffering=1) as out:
        for i, row in enumerate(rows):
            begin = time.perf_counter()
            unit = dict(index=i, id=row["id"], exclusion=None)
            print(json.dumps(dict(row, opened=utc())), file=log)
            execution["attempted"] += 1
            try:
                x, info = decode(row, seen)
                print(json.dumps(dict(info, decoded=utc())), file=log)
                execution["decoded"] += 1
                execution["continuous_seconds"] += info["continuous_seconds"]
                power = spectra(x, 160)
                unit["power"] = power.tolist()
                peaks = peak_hz(power)
            except ValueError as exc:
                if str(exc) not in ("incomplete_crop", "nonfinite_signal", "constant_window", "zero_denominator"):
                    raise
                unit["exclusion"] = str(exc)
                exclusions[str(exc)] += 1
            else:
                # Surrogate failures must stop the run, never exclude a participant.
                surrogate = surrogate_delta(x, 160, i)
                a, b = agreement(peaks).tolist()
                delta = a - b
                unit.update(peak_hz=peaks.tolist(), A=a, B=b, delta=delta,
                            surrogate_delta=surrogate.tolist(), C=(delta * SURROGATES - surrogate.sum()) / SURROGATES)
                valid.append(peaks)
                surrogate_rows.append(surrogate)
            print(json.dumps(unit, allow_nan=False), file=out)
            if i == 0:
                elapsed = time.perf_counter() - begin
                write_json(REPORT / "estimate.json", dict(first_person_s=elapsed, projected_s=elapsed * len(rows),
                                                          first_included=bool(valid)))
    result, draws = summarize(np.array(valid).reshape(-1, 4), np.array(surrogate_rows), BOOT_SEED)
    if draws is not None:
        with (LOCAL / "bootstrap.npy").open("xb") as f:
            np.save(f, draws, allow_pickle=False)
    result.update(run="d02", stage="D", excluded=len(rows) - len(valid), exclusions=dict(exclusions),
                  unique_edf_bytes=sum(int(r["bytes"]) for r in rows), duplicate_signals_across_ids=0,
                  overlap_ids=0, peak_order=HALVES, bootstrap_columns=COLUMNS,
                  power_axes=["O1,O2", "12 consecutive 4 s windows", "bins 28 to 52, step 0.25 Hz"],
                  number_of_surrogates=len(valid) * SURROGATES, deviations=[])
    write_json(REPORT / "results.json", result)


def main():
    start = time.perf_counter()
    if REPORT.exists() or LOCAL.exists() or not __debug__:
        raise RuntimeError("d02 reserved or assertions disabled")
    test = "tests/test_eeg_peak.py"
    args = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
    tests = subprocess.run([sys.executable, *args], cwd=ROOT, timeout=40, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(tests.stdout, flush=True)
    tests.check_returncode()
    test_seconds = time.perf_counter() - start
    REPORT.mkdir()
    write_json(REPORT / "STARTED", dict(stage="D", run="d02", utc=utc()))
    LOCAL.mkdir(mode=0o700)
    execution = dict(stage="D", run="d02", status="incomplete", attempted=0, decoded=0,
                     continuous_seconds=0, network_bytes=0)
    try:
        with (REPORT / "controls.txt").open("x") as f:
            f.write(tests.stdout)
        rows = manifest()
        files = [Path(__file__), ROOT / test, CYCLE / "log.md", CYCLE / "runs/m02/summary.json",
                 DATA / "m02/D.csv", REPORT / "controls.txt", REPORT / "STARTED"]
        readers = {
            "run_eeg_alpha.py": "5d6a1e9605af0b3a3036ef91cb0a3f220879db900a08d8895cfc9217168c8b91",
            "run_eeg_reference.py": "a99ad3872d2ba0456520c49cfd20d6d21a5cb7c960fe3812b52c152f4d0fa6a8",
            "download_eeg_reference.py": "da37286e6cdd3a16b2bac9eb742570dc0c1caf118ec11c832d11a592200d3368",
            "eeg_reference_audit.py": "a8d9c3b2da3a962f3551ed156077bce98d2a08cbf5e773d2b6fc8096dd5bdfd7",
        }
        for name, digest in readers.items():
            path = ROOT / "scripts" / name
            if sha(path) != digest:
                raise RuntimeError("Decoder changed")
            files.append(path)
        write_json(REPORT / "inputs.json", dict(
            stage="D", run="d02", command="rtk proxy timeout 360 .venv/bin/python -B scripts/run_eeg_peak.py",
            tests=".venv/bin/python " + " ".join(args), test_seconds=test_seconds,
            python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
            pytest=version("pytest"), system=platform.platform(), phase_seed=PHASE_SEED,
            phase_stream="PCG64(SeedSequence([phase_seed, 0, index_before_QC]))",
            surrogate_count=SURROGATES, bootstrap_rng="PCG64", bootstrap_seed=BOOT_SEED,
            bootstrap_draws=DRAWS, timeout_s=360, test_timeout_s=40,
            input_sha256={str(p.relative_to(ROOT)): sha(p) for p in files}))
        evaluate(rows, execution)
        execution["status"] = "completed"
    finally:
        files = sorted(LOCAL.iterdir()) + sorted(REPORT.iterdir())
        execution.update(output_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                         finished_utc=utc(), elapsed_s=time.perf_counter() - start)
        write_json(REPORT / "execution.json", execution)


if __name__ == "__main__":
    main()
