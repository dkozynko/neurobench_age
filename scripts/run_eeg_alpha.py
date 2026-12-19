"""20261219-alpha, D only. Window selection and paired alpha reactivity."""
import csv
import hashlib
import json
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import periodogram

from download_eeg_reference import OUT, ROOT, TOTAL, WORK, sha, utc, write_json
from eeg_reference_audit import CHANNELS, IDS
from run_eeg_reference import read_edf

CYCLE = ROOT / "research/cycles/20261219-alpha"
DATA = ROOT / "data/20261219-alpha"
REPORT = CYCLE / "runs/d01"
LOCAL = DATA / "d01"
SPEC = "5d615cf463895e594887f3591e9275e83b52dae03ee859b074f5829c00f53006"
SPLIT = "700e3f32f0bfb38854b78dbcc7064009a9fb8be6ad6ceaedf34a084907860c2b"
CHANNEL_PAIR = ("O1", "O2")
METRICS = ("next", "same", "next_minus_far")
SEED = 2026121902
DRAWS = 9999


def band_powers(x, fs):
    """Two channels, twelve blocks, two independent halves per block."""
    halves = x.reshape(2, 12, 2, 2 * fs)
    if not np.isfinite(halves).all():
        raise ValueError("nonfinite_signal")
    if np.any(np.ptp(halves, axis=-1) == 0):
        raise ValueError("constant_half")
    f, p = periodogram(halves, fs=fs, window="hann", detrend="constant", scaling="density")
    broad = (2 <= f) & (f <= 30)
    outside = (f < 7) | (f > 13)
    alpha = p[..., (8 <= f) & (f <= 12)].sum(axis=-1) * 0.5
    if np.any(alpha <= 0):
        raise ValueError("nonpositive_alpha")
    scores = {k: p[:, :, 0, mask].sum(axis=-1) * 0.5
              for k, mask in (("A", broad), ("B", broad & outside))}
    return scores, 10 * np.log10(alpha)


def select(scores, db):
    records = {}
    for j, channel in enumerate(CHANNEL_PAIR):
        record = {"alpha_db": db[j].tolist()}
        for key in ("A", "B"):
            first = scores[key][j]
            ix = np.argsort(first, kind="stable")[:6]
            record[key] = dict(scores=first.tolist(), selected=ix.tolist(),
                               same=db[j, ix, 0].mean(), next=db[j, ix, 1].mean(),
                               far=db[j, (ix + 6) % 12, 1].mean())
        record["intersection"] = sorted(set(record["A"]["selected"]) & set(record["B"]["selected"]))
        records[channel] = record
    return records


def contrasts(eo, ec):
    components, delta = {}, {}
    for label in ("next", "same", "far"):
        effects = {k: [ec[c][k][label] - eo[c][k][label] for c in CHANNEL_PAIR] for k in ("A", "B")}
        components[label] = effects
        delta[label] = np.mean(np.subtract(effects["A"], effects["B"]))
    delta["next_minus_far"] = delta["next"] - delta["far"]
    return components, delta


def bootstrap(values):
    rng = np.random.Generator(np.random.PCG64(SEED))
    n = len(values)
    ix = rng.integers(0, n, size=(DRAWS, n))
    draws = values[ix].mean(axis=1)
    low, high = np.quantile(draws, (0.025, 0.975), axis=0, method="linear")
    loo = (values.sum(axis=0) - values) / (n - 1)
    stats = {k: dict(mean=v.mean(), sd=v.std(ddof=1), median=np.median(v), lower=low[j],
                     upper=high[j], loo_min=loo[:, j].min(), loo_max=loo[:, j].max())
             for j, (k, v) in enumerate(zip(METRICS, values.T, strict=True))}
    return stats, draws


def check_rows(rows, reserved):
    expected = [(s, f"{s}/{s}{run}.edf", run, cond)
                for s in IDS for run, cond in (("R01", "EO"), ("R02", "EC"))]
    actual = [(r["id"], r["path"], r["run"], r["condition"]) for r in rows]
    if actual != expected or reserved.intersection(IDS):
        raise RuntimeError("D allowlist, pairing or participant overlap")
    if sum(int(r["bytes"]) for r in rows) != TOTAL or len({r["edf_sha256"] for r in rows}) != len(rows):
        raise RuntimeError("D size or duplicate hashes")


def manifest():
    if sha(CYCLE / "log.md") != SPEC or sha(CYCLE / "runs/m01/summary.json") != SPLIT:
        raise RuntimeError("Specification or allocation changed")
    split = json.loads((CYCLE / "runs/m01/summary.json").read_text())["manifests"]
    for key in ("D", "roles"):
        if sha(DATA / f"m01/{key}.csv") != split[key]["sha256"]:
            raise RuntimeError("Manifest hash mismatch")
    with (DATA / "m01/D.csv").open() as f, (DATA / "m01/roles.csv").open() as g:
        rows = list(csv.DictReader(f))
        check_rows(rows, {r["id"] for r in csv.DictReader(g)})
    previous = json.loads((OUT / "freeze.json").read_text())
    if previous["verified_edfs"] != len(rows) or previous["cross_person_duplicates"] != 0:
        raise RuntimeError("Previous integrity check failed")
    for name, digest in previous["sha256"].items():
        if name.startswith("scripts/") and sha(ROOT / name) != digest:
            raise RuntimeError("Previously verified reader changed")
    return rows


def decode(row, seen):
    path = WORK / row["path"]
    if path.resolve() != path or path.stat().st_size != int(row["bytes"]) or sha(path) != row["edf_sha256"]:
        raise RuntimeError("EDF path, size or digest mismatch")
    x, info = read_edf(path)
    start = (x.shape[1] - 48 * 160) // 2
    central = x[:, start:start + 48 * 160]
    target = central[[CHANNELS.index(c) for c in CHANNEL_PAIR]]
    for name, a in (("full", x), ("central", central), ("occipital", target)):
        digest = hashlib.sha256(a.astype("<f8", copy=False).tobytes()).hexdigest()
        if seen.setdefault((name, digest), row["id"]) != row["id"]:
            raise RuntimeError("Cross-person signal duplicate")
        info[name + "_sha256"] = digest
    return target, info


def main():
    start = time.perf_counter()
    signal.alarm(250)
    if REPORT.exists() or LOCAL.exists():
        raise RuntimeError("d01 already reserved")
    test = "tests/test_eeg_alpha.py"
    args = ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
    controls = subprocess.run([sys.executable, *args], cwd=ROOT, timeout=40,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(controls.stdout)
    controls.check_returncode()
    tested = time.perf_counter() - start
    REPORT.mkdir()
    write_json(REPORT / "STARTED", {"stage": "D", "run": "d01", "utc": utc()})
    LOCAL.mkdir(mode=0o700)
    with (REPORT / "controls.txt").open("x") as f:
        f.write(controls.stdout)
    rows = manifest()
    files = [Path(__file__), ROOT / test, CYCLE / "log.md", CYCLE / "runs/m01/summary.json",
             DATA / "m01/D.csv", DATA / "m01/roles.csv", OUT / "freeze.json", REPORT / "controls.txt"]
    files += [ROOT / "scripts" / s for s in ("run_eeg_reference.py", "download_eeg_reference.py",
                                            "eeg_reference_audit.py")]
    run = dict(stage="D", run="d01", command="rtk proxy .venv/bin/python -B scripts/run_eeg_alpha.py",
               tests=".venv/bin/python " + " ".join(args), test_seconds=tested,
               python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
               system=platform.platform(), seed=SEED, bootstrap_draws=DRAWS, timeout_s=250,
               input_sha256={str(p.relative_to(ROOT)): sha(p) for p in files})
    write_json(REPORT / "inputs.json", run)
    seen, values = {}, []
    seconds = 0
    with (LOCAL / "access.jsonl").open("x", buffering=1) as log, (LOCAL / "pairs.jsonl").open("x", buffering=1) as out:
        for i in range(0, len(rows), 2):
            begin = time.perf_counter()
            pair = dict(id=rows[i]["id"], exclusions={})
            for row in rows[i:i + 2]:
                cond = row["condition"]
                print(json.dumps(dict(row, opened=utc())), file=log)
                try:
                    x, info = decode(row, seen)
                    print(json.dumps(dict(info, decoded=utc())), file=log)
                    seconds += info["continuous_seconds"]
                    pair[cond] = select(*band_powers(x, 160))
                except ValueError as exc:
                    if str(exc) not in ("nonfinite_signal", "constant_half", "nonpositive_alpha"):
                        raise
                    pair["exclusions"][cond] = str(exc)
            if not pair["exclusions"]:
                pair["EC_minus_EO"], pair["delta"] = contrasts(pair["EO"], pair["EC"])
                values.append([pair["delta"][k] for k in METRICS])
            print(json.dumps(pair, allow_nan=False), file=out)
            if i == 0:
                first = time.perf_counter() - begin
                write_json(REPORT / "estimate.json", dict(first_pair_s=first, projected_pairs_s=first * len(IDS)))
    stats, draws = bootstrap(np.array(values))
    with (LOCAL / "bootstrap.npy").open("xb") as f:
        np.save(f, draws, allow_pickle=False)
    write_json(REPORT / "results.json", dict(
        stage="D", run="d01", n=len(values), excluded=len(IDS) - len(values),
        verified_edfs=len(rows), unique_edf_bytes=TOTAL, network_bytes=0, continuous_s=seconds,
        crop_s=len(rows) * 48, duplicate_signals_across_ids=0, overlap_ids=0, channel_order=CHANNEL_PAIR,
        block_index_base=0, alpha_db_columns=["same", "next"], bootstrap_columns=METRICS, statistics_dB=stats,
        outputs_sha256={p.name: sha(p) for p in sorted(LOCAL.iterdir())}, deviations=[],
        finished_utc=utc(), elapsed_s=time.perf_counter() - start))


if __name__ == "__main__":
    main()
