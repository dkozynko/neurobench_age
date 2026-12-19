"""Audit HBN Release 8 and extract the v1 person-level covariance by HTTP range."""

import argparse
import csv
import hashlib
import io
import json
import re
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from neurobench_age.data.openneuro_manifest import RELEASE_TO_DATASET
from resting_eeg_features import covariance


DATASET = RELEASE_TO_DATASET["R8"]
VERSION = "1.0.1"
COMMIT = "dafd2b033081cc9fa3b8bd4a61dc1fab0416ab8a"
GIT = f"https://raw.githubusercontent.com/OpenNeuroDatasets/{DATASET}/{COMMIT}"
FILES = f"https://openneuro.org/crn/datasets/{DATASET}/snapshots/{VERSION}/files"
CHANNELS = ["E24", "E124", "E36", "E104", "E52", "E92", "E70", "E83"]
CAP = 3 * 1024**3 - 6 * 1024**2  # Reserve preflight traffic.
LOCK = threading.Lock()


def rows(text):
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


class Transfer:
    """Reserve each capped HTTP response before reading; persist costs across restarts."""

    def __init__(self, work):
        self.log = work / "transfer.jsonl"
        self.charged = (
            sum(json.loads(line) for line in self.log.read_text().splitlines())
            if self.log.exists()
            else 0
        )
        self.payload = 0

    def charge(self, n):
        with LOCK:
            if self.charged + n > CAP:
                raise RuntimeError("HBN transfer budget exhausted")
            self.charged += n
            with self.log.open("a") as out:
                out.write(f"{n}\n")

    def get(self, url, limit, start=None):
        headers = (
            {} if start is None else {"Range": f"bytes={start}-{start + limit - 1}"}
        )
        for attempt in range(2):
            self.charge(limit)
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=40) as response:
                    if start is not None:
                        pattern = rf"bytes {start}-{start + limit - 1}/(\d+)"
                        match = re.fullmatch(
                            pattern, response.headers.get("Content-Range", "")
                        )
                        if response.status != 206 or not match:
                            raise ValueError("range_not_honored")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) > limit:
                        raise ValueError("response_exceeds_limit")
                    body = response.read(limit)
                    if start is not None and len(body) != limit:
                        raise OSError("incomplete range")
                    if start is None and len(body) == limit and length is None:
                        raise ValueError("metadata_response_at_limit")
                    final = response.geturl()
                    total = int(match[1]) if start is not None else len(body)
                self.charge(len(body) - limit)
                with LOCK:
                    self.payload += len(body)
                return body, final, total
            except (OSError, TimeoutError) as error:
                if (
                    isinstance(error, urllib.error.HTTPError)
                    and error.code < 500
                    and error.code != 429
                ):
                    raise
                if attempt:
                    raise
                time.sleep(1)

    def metadata(self, url, limit=65536):
        return self.get(url, limit)[0].decode("utf-8")


def rest_interval(events):
    # Markers delimit the task; an interruption invalidates a run crossing it.
    intervals = []
    first = previous = None
    last_name = None
    for event in events:
        name = event["value"]
        if name in {"boundary", "break cnt", "resting_start"}:
            if first is not None:
                intervals.append((first, previous))
            first = previous = last_name = None
            continue
        if name not in {"instructed_toOpenEyes", "instructed_toCloseEyes"}:
            continue
        t = float(event["onset"])
        low, high = (15, 25) if last_name == "instructed_toOpenEyes" else (35, 45)
        if previous is None or name == last_name or not low <= t - previous <= high:
            if first is not None:
                intervals.append((first, previous))
            first = t
        previous, last_name = t, name
    if first is not None:
        intervals.append((first, previous))
    if not intervals or max(b - a for a, b in intervals) < 120:
        raise ValueError("no_verified_120s_rest_interval")
    return max(intervals, key=lambda span: (span[1] - span[0], -span[0]))


def aligned(size):
    return (size + 7) // 8 * 8


def mat_signal(transfer, stem, channels, sidecar, interval, info):
    filename = stem.split("/")[-1] + "_eeg.set"
    path = stem + "_eeg.set"
    buf, url, total = transfer.get(f"{FILES}/{path.replace('/', ':')}", 8192, 0)
    if "versionId=" not in url or buf[126:128] != b"IM":
        raise ValueError("unversioned_or_unsupported_mat")
    info["version_id"] = url.split("versionId=", 1)[1]
    # The uncompressed MATLAB v5 EEGLAB export puts small scalar variables
    # before its two large arrays (times, data). Skip times without a download.
    pos = 128
    while pos + 64 <= len(buf):
        tag, size = struct.unpack_from("<II", buf, pos)
        if tag != 14:
            raise ValueError("unsupported_mat_array")
        if buf[pos + 48 : pos + 53] == b"times":
            break
        pos += 8 + aligned(size)
    else:
        raise ValueError("missing_mat_times")
    meta = loadmat(io.BytesIO(buf[:pos]), simplify_cells=True)
    nchan, ntime, sfreq = int(meta["nbchan"]), int(meta["pnts"]), float(meta["srate"])
    if (
        meta["filename"] != filename
        or "sub-" + meta["subject"] != path.split("/")[0]
        or meta["trials"] != 1
        or sfreq != sidecar["SamplingFrequency"]
        or nchan != sidecar["EEGChannelCount"]
        or nchan != len(channels)
        or abs(ntime / sfreq - sidecar["RecordingDuration"]) > 0.01
    ):
        raise ValueError("bids_mat_identity_or_dimensions_disagree")
    data_pos = pos + 8 + aligned(size)
    header = transfer.get(url, 64, data_pos)[0]
    tag, size = struct.unpack_from("<II", header)
    kind, nbytes = struct.unpack_from("<II", header, 48)
    if (
        tag != 14
        or header[44:48] != b"data"
        or kind != 7
        or nbytes != 4 * nchan * ntime
        or struct.unpack_from("<ii", header, 32) != (nchan, ntime)
    ):
        raise ValueError("unsupported_mat_signal")
    tail_pos = data_pos + 8 + aligned(size)
    if not 0 < total - tail_pos <= 2 * 1024**2:
        raise ValueError("unsupported_mat_tail")
    tail = transfer.get(url, total - tail_pos, tail_pos)[0]
    montage = loadmat(
        io.BytesIO(buf[:128] + tail), simplify_cells=True, variable_names=["chanlocs"]
    )["chanlocs"]
    names = [row["name"] for row in channels]
    if names != [electrode["labels"] for electrode in montage] or len(names) != len(
        set(names)
    ):
        raise ValueError("bids_mat_channel_order_disagrees")
    indices = []
    for name in CHANNELS:
        if name not in names:
            raise ValueError("missing_common_channel")
        idx = names.index(name)
        ch = channels[idx]
        if (
            ch["type"] != "EEG"
            or ch["units"] != "uV"
            or ch.get("status", "good").lower() == "bad"
        ):
            raise ValueError("channel_type_units_or_status")
        indices.append(idx)
    # Coordinates are from the fixed EGI HydroCel template in the first
    # decoded .set (EEGLAB +X anterior, +Y left). Detect montage changes.
    xyz = np.asarray([[montage[i][k] for k in ("X", "Y", "Z")] for i in indices])
    info["montage_sha256"] = hashlib.sha256(xyz.astype("<f8").tobytes()).hexdigest()
    a, b = interval
    count = round(30 * sfreq)
    start = int(np.floor((a + b) * sfreq / 2 - count / 2))
    if start < round(a * sfreq) or start + count > min(ntime, round(b * sfreq)):
        raise ValueError("rest_interval_outside_data")
    info.update(rest_start_s=a, rest_end_s=b, extract_start_s=start / sfreq)
    body = transfer.get(url, count * nchan * 4, data_pos + 56 + start * nchan * 4)[0]
    return np.frombuffer(body, dtype="<f4").reshape(count, nchan)[:, indices].T.astype(
        "<f8"
    ), sfreq


def process(row, cache, transfer):
    sub = row["participant_id"]
    cached = cache / f"{sub}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    info = {"id": sub, "status": "excluded", "signal_read": False}
    stem = f"{sub}/eeg/{sub}_task-RestingState"
    try:
        if row["sex"] not in {"F", "M"} or not np.isfinite(float(row["age"])):
            raise ValueError("missing_source_label_or_age")
        sidecar = json.loads(transfer.metadata(f"{GIT}/{stem}_eeg.json"))
        if (
            sidecar["TaskName"] != "RestingState"
            or sidecar["RecordingType"] != "continuous"
        ):
            raise ValueError("not_continuous_rest")
        channels = rows(transfer.metadata(f"{GIT}/{stem}_channels.tsv"))
        events = rows(transfer.metadata(f"{GIT}/{stem}_events.tsv"))
        interval = rest_interval(events)
        signal, hz = mat_signal(transfer, stem, channels, sidecar, interval, info)
        info["signal_read"] = True
        info["signal_sha256"] = hashlib.sha256(signal.tobytes(order="C")).hexdigest()
        matrix, n_good = covariance(signal, hz)
        info.update(status="included", matrix=matrix.tolist(), n_good=int(n_good))
    except ValueError as exc:
        info["reason"] = str(exc)
    except OSError as exc:
        return {
            **info,
            "status": "access_error",
            "reason": type(exc).__name__ + ": " + str(exc),
        }
    temp = cached.with_suffix(".partial")
    temp.write_text(json.dumps(info))
    temp.replace(cached)
    return info


def write_csv(path, records, fields):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    work = args.work
    feature_file = Path(__file__).with_name("resting_eeg_features.py")
    pipeline_sha = hashlib.sha256(
        Path(__file__).read_bytes() + feature_file.read_bytes()
    ).hexdigest()
    cache = work / ("subjects_" + pipeline_sha[:16])
    cache.mkdir(parents=True, exist_ok=True)
    transfer = Transfer(work)
    roster = rows(transfer.metadata(f"{GIT}/participants.tsv", 150000))
    roster.sort(key=lambda row: row["participant_id"])
    if len(set(r["participant_id"] for r in roster)) != len(roster):
        raise ValueError("duplicate HBN participant IDs")
    eligible = [r for r in roster if r["RestingState"] == "available"]
    if not args.smoke:
        tree_url = f"https://api.github.com/repos/OpenNeuroDatasets/{DATASET}/git/trees/{COMMIT}?recursive=1"
        tree = json.loads(transfer.metadata(tree_url, 24 * 1024**2))
        if tree["truncated"]:
            raise ValueError("incomplete inventory")
        actual = {
            f["path"]
            for f in tree["tree"]
            if "task-RestingState" in f["path"] and f["path"].endswith("_eeg.set")
        }
        expected = {
            f"{r['participant_id']}/eeg/{r['participant_id']}_task-RestingState_eeg.set"
            for r in eligible
        }
        if expected != actual:
            raise ValueError(
                f"manifest vs tree: missing={len(expected - actual)}, additional={len(actual - expected)}"
            )
    selected = eligible[:1] if args.smoke else eligible
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, record in enumerate(
            pool.map(lambda row: process(row, cache, transfer), selected), 1
        ):
            results.append(record)
            if i % 20 == 0:
                print(f"{i}/{len(selected)}", flush=True)
    out = work / "smoke" if args.smoke else work
    out.mkdir(exist_ok=True)
    keep = [r for r in results if r["status"] == "included"]
    if len({r.get("montage_sha256") for r in results if r.get("montage_sha256")}) > 1:
        raise ValueError(
            "different HBN common-channel templates; inspect before pooling"
        )
    covs = np.asarray([r["matrix"] for r in keep], dtype=float).reshape(-1, 7, 7)
    np.savez(
        out / "cohort.npz",
        ids=np.asarray([r["id"] for r in keep], dtype=str),
        covs=covs,
        signal_hashes=np.asarray([r["signal_sha256"] for r in keep], dtype=str),
    )
    write_csv(
        out / "labels.csv",
        [{"id": r["participant_id"], **r} for r in roster],
        ["id", "sex", "age"],
    )
    ledger = {r["id"]: r for r in results}
    records = [
        ledger.get(
            r["participant_id"],
            {
                "id": r["participant_id"],
                "status": "not_attempted"
                if r["RestingState"] == "available"
                else "excluded",
                "reason": "smoke_limit"
                if r["RestingState"] == "available"
                else "manifest_resting_state_unavailable",
            },
        )
        for r in roster
    ]
    write_csv(
        out / "ledger.csv",
        records,
        [
            "id",
            "status",
            "reason",
            "signal_read",
            "n_good",
            "rest_start_s",
            "rest_end_s",
            "extract_start_s",
            "version_id",
            "signal_sha256",
            "montage_sha256",
        ],
    )
    audit = dict(
        dataset=DATASET,
        snapshot=VERSION,
        commit=COMMIT,
        extraction_sha256=pipeline_sha,
        roster=len(roster),
        manifest_available=len(eligible),
        inventory_set_paths=None if args.smoke else len(actual),
        attempted=len(selected),
        decoded=sum(r["signal_read"] for r in results),
        included=len(keep),
        reasons=Counter(r["reason"] for r in records if r.get("reason")),
        charged_bytes=transfer.charged,
        successful_response_bytes_this_invocation=transfer.payload,
        montage_digests=sorted(
            {r["montage_sha256"] for r in results if "montage_sha256" in r}
        ),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if any(r["status"] == "access_error" for r in results):
        raise SystemExit("HBN access error(s); re-run within the remaining budget")


if __name__ == "__main__":
    main()
