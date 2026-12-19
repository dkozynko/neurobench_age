"""Audit LEMON nm000179 v1.0.0 and extract one covariance per eligible BIDS record."""

import argparse
import configparser
import csv
import hashlib
import io
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
import resting_eeg_features
from resting_eeg_features import CHANNELS, covariance


BASE = "https://data.nemar.org/nm000179/v1.0.0/"
DEMOGRAPHICS = (
    "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
    "Behavioural_Data_MPILMBB_LEMON/META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv"
)
MANIFEST_SHA = "2dafdfb1058a33c29bfe7cfd81a9f399d6c4f44186b6db9325ce9d9d87007dc7"
DEMOGRAPHICS_SHA = "31a85f8723f2d2be63303dbeabd35aef8e762c4f1155750fdd849030cd68a07c"


def table(data, delimiter="\t"):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=delimiter))


class Transfer:
    """Reserve the maximum response payload before each attempt, including failed reads."""

    def __init__(self, work):
        self.work = work
        self.feature_sha256 = hashlib.sha256(Path(resting_eeg_features.__file__).read_bytes()).hexdigest()
        self.features = work / "features" / self.feature_sha256
        self.features.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.budget = work / "reserved_bytes.txt"
        # Reserve the full discovery allowance, including traffic outside this command.
        self.reserved = int(self.budget.read_text()) if self.budget.exists() else 6 * 2**20

    def get(self, url, size, offset=None, total=None):
        for attempt in range(2):
            with self.lock:
                if self.reserved + size > 5 * 2**30:
                    raise RuntimeError("LEMON 5 GiB download allowance exhausted")
                self.reserved += size
                self.budget.write_text(str(self.reserved))
            headers = {}
            if offset is not None:
                headers["Range"] = f"bytes={offset}-{offset + size - 1}"
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    if offset is not None:
                        expected = f"bytes {offset}-{offset + size - 1}/{total}"
                        if response.status != 206 or response.headers.get("Content-Range") != expected:
                            raise ValueError("incorrect HTTP Range response")
                    data = response.read(size)
                    if offset is not None and len(data) != size:
                        raise OSError("incomplete range")
                    return data
            except OSError:
                if attempt:
                    raise
                time.sleep(1)

    def metadata(self, path, url, size, checksum, algorithm="sha256"):
        if not path.exists():
            path.write_bytes(self.get(url, size))
        data = path.read_bytes()
        if algorithm == "git":
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        elif algorithm == "sha256":
            digest = hashlib.sha256(data).hexdigest()
        else:
            raise ValueError(f"unknown checksum algorithm {algorithm}")
        if digest != checksum:
            raise ValueError(f"metadata checksum mismatch for {path.name}")
        return data

    def entry(self, entry):
        path = self.work / "sidecars" / entry["checksum"]
        return self.metadata(path, entry["bytes_url"], entry["size"], entry["checksum"],
                             entry["checksum_algorithm"])


def recording(transfer, files, sid, channel_tables, mode):
    base = f"{sid}/eeg/{sid}_task-resting"
    signal = files[base + "_eeg.eeg"]
    record = {"id": sid, "status": "eligible_metadata", "sfreq": 0.0,
              "n_good": 0, "signal_bytes": 0, "signal_hash": ""}
    if base + "_events.tsv" not in files:
        record["status"] = "missing_rest_events"
        return record, None
    header = transfer.entry(files[base + "_eeg.vhdr"]).decode("utf-8-sig")
    conf = configparser.ConfigParser(interpolation=None)
    conf.read_string(header.split("\n", 1)[1])
    common = conf["Common Infos"]
    if (common["DataOrientation"] != "MULTIPLEXED" or common["DataFormat"] != "BINARY"
            or conf["Binary Infos"]["BinaryFormat"] != "IEEE_FLOAT_32"
            or conf["Binary Infos"].get("UseBigEndianOrder", "NO") != "NO"
            or common["DataFile"] != signal["path"].split("/")[-1]):
        raise ValueError("unrecognized BrainVision format or inconsistent filename")
    n_ch = int(common["NumberOfChannels"])
    sfreq = 1e6 / float(common["SamplingInterval"])
    record["sfreq"] = sfreq
    chan = [conf["Channel Infos"][f"Ch{i}"].split(",") for i in range(1, n_ch + 1)]
    channel_rows = channel_tables[files[base + "_channels.tsv"]["checksum"]]
    names = [c[0] for c in chan]
    if names != [r["name"] for r in channel_rows] or len(names) != len(set(names)):
        raise ValueError("channel identifiers disagree")
    if not set(CHANNELS).issubset(names):
        record["status"] = "missing_channel"
        return record, None
    indexes = [names.index(name) for name in CHANNELS]
    for i in indexes:
        row = channel_rows[i]
        if (row["type"] != "EEG" or row["units"] != "µV" or chan[i][3] != "µV"
                or float(row["sampling_frequency"]) != sfreq):
            raise ValueError("channel type, unit or sampling frequency mismatch")
        if row["status"] != "good":
            record["status"] = "bad_channel"
            return record, None
    stride = 4 * n_ch
    n_times, remainder = divmod(signal["size"], stride)
    if remainder:
        raise ValueError("incomplete multiplexed sample")
    count = round(30 * sfreq)
    start = (n_times - count) // 2
    events = table(transfer.entry(files[base + "_events.tsv"]))
    markers = [int(e["sample"]) for e in events
               if e["trial_type"].replace(" ", "") in {"Stimulus/S200", "Stimulus/S210"}]
    if not markers or start < min(markers) or start + count - 1 > max(markers):
        record["status"] = "unverified_rest_interval"
        return record, None
    if mode == "audit":
        return record, None

    saved = transfer.features / f"{sid}.npz"
    if saved.exists():
        with np.load(saved, allow_pickle=False) as data:
            return json.loads(str(data["record"])), data["cov"]
    raw = transfer.get(signal["bytes_url"], count * stride, start * stride, signal["size"])
    samples = np.frombuffer(raw, dtype="<f4").reshape(count, n_ch)
    uv = np.ascontiguousarray(samples[:, indexes].T, dtype="<f8")
    uv *= np.array([float(chan[i][2]) for i in indexes])[:, None]
    record.update(signal_bytes=len(raw), signal_hash=hashlib.sha256(uv.tobytes()).hexdigest())
    try:
        matrix, good = covariance(uv, sfreq)
        record.update(status="included", n_good=int(good))
    except ValueError as exc:
        record["status"] = str(exc)
        matrix = np.empty((0, 0))
    temporary = saved.with_suffix(".tmp.npz")
    np.savez(temporary, record=json.dumps(record), cov=matrix)
    temporary.replace(saved)
    return record, matrix


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "smoke", "full"))
    parser.add_argument("--work", type=Path, default=Path("/private/tmp/resting_eeg_c2/lemon"))
    args = parser.parse_args()
    work = args.work
    for d in ("sidecars", "features"):
        (work / d).mkdir(parents=True, exist_ok=True)
    transfer = Transfer(work)
    manifest = json.loads(transfer.metadata(work / "manifest.json", BASE + "manifest.json",
                                             610000, MANIFEST_SHA))
    files = {f["path"]: f for f in manifest}
    if len(files) != len(manifest):
        raise ValueError("duplicate paths in manifest")
    demographic_rows = table(transfer.metadata(work / "original.csv", DEMOGRAPHICS,
                                                120000, DEMOGRAPHICS_SHA), ",")
    demographics = {r["ID"]: r for r in demographic_rows}
    bids = table(transfer.entry(files["participants.tsv"]))
    ids = sorted(r["participant_id"] for r in bids)
    if len(demographics) != len(demographic_rows) or len(ids) != len(set(ids)):
        raise ValueError("duplicate participant identifier")
    labels = []
    for r in bids:
        sid = r["participant_id"]
        source = demographics[sid]
        sex = {"1": "F", "2": "M"}[source["Gender_ 1=female_2=male"]]
        if r["sex"] not in {"n/a", sex} or source["Age"] in {"", "n/a"}:
            raise ValueError("inconsistent demographic join")
        labels.append({"id": sid, "sex": sex, "age": source["Age"]})
    write_rows(work / "labels.csv", labels)
    signals = [v for k, v in files.items() if k.endswith("_eeg.eeg")]
    if sorted(r["path"].split("/")[0] for r in signals) != ids:
        raise ValueError("expected one primary BIDS recording per participant")
    if len(set(r["checksum"] for r in signals)) != len(signals):
        raise ValueError("duplicate full signal checksums")
    channel_tables = {}
    for k, v in files.items():
        if k.endswith("_channels.tsv") and v["checksum"] not in channel_tables:
            channel_tables[v["checksum"]] = table(transfer.entry(v))
    selected = ids[:1] if args.mode == "smoke" else ids
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda sid: recording(transfer, files, sid, channel_tables, args.mode),
                                selected))
    records = [r for r, _ in results]
    write_rows(work / ("ledger.csv" if args.mode == "full" else args.mode + "_ledger.csv"), records)
    included = [(r, m) for r, m in results if r["status"] == "included"]
    if args.mode != "audit":
        hashes = [r["signal_hash"] for r, _ in included]
        if len(set(hashes)) != len(hashes):
            raise ValueError("duplicate decoded signal")
        path = work / ("cohort.npz" if args.mode == "full" else "smoke.npz")
        np.savez(path, ids=np.array([r["id"] for r, _ in included], dtype=str),
                 covs=np.array([mat for _, mat in included]).reshape(-1, 7, 7),
                 signal_hashes=np.array(hashes, dtype=str))
    audit = {
        "mode": args.mode, "bids_people": len(bids), "bids_recordings": len(signals),
        "demographic_people": len(demographics), "demographic_people_without_bids": len(demographics.keys() - set(ids)),
        "bids_missing_sex": sum(r["sex"] == "n/a" for r in bids),
        "linked_sex_counts": dict(Counter(r["sex"] for r in labels)),
        "unique_file_hashes": len(set(r["checksum"] for r in signals)),
        "status_counts": dict(Counter(r["status"] for r in records)),
        "verified_signal_reads": sum(bool(r["signal_bytes"]) for r in records),
        "successful_signal_bytes": sum(r["signal_bytes"] for r in records),
        "reserved_byte_upper_bound": transfer.reserved,
        "feature_code_sha256": transfer.feature_sha256,
    }
    out = work / ("audit.json" if args.mode == "full" else args.mode + "_summary.json")
    out.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
