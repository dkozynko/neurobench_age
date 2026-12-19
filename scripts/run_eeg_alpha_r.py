"""Single-use Dortmund R check for the frozen December 19 alpha observation."""
import csv
import hashlib
import http.client
import json
import platform
import re
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scipy

import run_eeg_alpha as d
from download_eeg_reference import ROOT, sha, utc, write_json

RULE = "3c2dd02e248455c480dcb6ce5f1c190d09ab4f2ef4845fbd4fe14b6a3bdef59e"
CALCULATION = "5d6a1e9605af0b3a3036ef91cb0a3f220879db900a08d8895cfc9217168c8b91"
ALLOWLIST = "71e9e950474a1d9fe24adbec875877b2f5bb6aff38368a3c3b9974202f949296"
REPORT = d.CYCLE / "runs/r01"
LOCAL = d.DATA / "r01"
COMMAND = "rtk proxy .venv/bin/python -B scripts/run_eeg_alpha_r.py"
HEADER = 16896
CAP = 900_000_000
OVERHEAD = 262144


def check_rows(rows, roles):
    ids = [r["id"] for r in roles if r["role"] == "R"]
    if len(ids) != 64 or len(rows) != 128 or len({r["id"] for r in roles}) != len(roles):
        raise RuntimeError("participant overlap or membership")
    if len({r["edf_sha256"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate EDF hash")
    for i, row in enumerate(rows):
        sid = ids[i // 2]
        cond, task = (("EO", "EyesOpen"), ("EC", "EyesClosed"))[i % 2]
        name = f"{sid}/ses-1/eeg/{sid}_ses-1_task-{task}_acq-pre_eeg.edf"
        if (row["id"], row["condition"], row["path"]) != (sid, cond, name):
            raise RuntimeError("not a permitted paired R path")
        n = int(row["seconds"])
        if (int(row["fs"]) != 1000 or len(set(row["channels"].split())) != 64
                or int(row["bytes"]) - HEADER not in (n * 130000, (n + 1) * 130000)):
            raise RuntimeError("R metadata mismatch")


def manifest():
    state = ROOT / "research/STATE.md"
    latest = state.read_text().rsplit("\n## ", 1)[-1]
    if "R=started, T=sealed" not in latest or RULE not in latest or "runs/r01/" not in latest:
        raise RuntimeError("r01 state mismatch")
    split = d.CYCLE / "runs/m01/summary.json"
    protocol = d.CYCLE / "repeat-v1.md"
    r_csv, roles_csv = (d.DATA / "m01" / name for name in ("R.csv", "roles.csv"))
    if sha(split) != d.SPLIT or sha(protocol) != RULE or sha(Path(d.__file__)) != CALCULATION:
        raise RuntimeError("frozen inputs changed")
    metadata = json.loads(split.read_text())
    if (metadata["DOI"] != "doi:10.18112/openneuro.ds005385.v1.0.3"
            or sha(r_csv) != ALLOWLIST or sha(roles_csv) != metadata["manifests"]["roles"]["sha256"]):
        raise RuntimeError("release or allowlist changed")
    with r_csv.open() as f, roles_csv.open() as g:
        rows = list(csv.DictReader(f))
        check_rows(rows, list(csv.DictReader(g)))
    files = [Path(__file__), ROOT / "tests/test_eeg_alpha_r.py", Path(d.__file__), split, protocol,
             r_csv, roles_csv, state, ROOT / "scripts/download_eeg_reference.py",
             ROOT / "scripts/run_eeg_reference.py", ROOT / "scripts/eeg_reference_audit.py"]
    write_json(REPORT / "inputs.json", dict(
        stage="R", run="r01", command=COMMAND, timeout_s=1200, http_cap=CAP, concurrent=4,
        python=platform.python_version(), system=platform.platform(), numpy=np.__version__,
        scipy=scipy.__version__, pytest=version("pytest"), seed=d.SEED, draws=d.DRAWS,
        input_sha256={str(p.relative_to(ROOT)): sha(p) for p in files}))
    return rows


def label(name):
    name = re.sub(r"^eeg\s+", "", name.strip(" .\0").casefold())
    return re.sub(r"(?:-|\s+)(?:ref|fcz)$", "", name)


def geometry(header, row):
    count = int(header[252:256])
    mode = header[192:236].strip(b" \x00")
    if (header[:8].strip() != b"0" or count != 65 or len(header) != HEADER or int(header[184:192]) != HEADER
            or mode not in (b"", b"EDF", b"EDF+C")):
        raise RuntimeError("unsupported or discontinuous EDF")
    records, duration = int(header[236:244]), float(header[244:252])
    names = [label(header[i:i + 16].decode("latin1")) for i in range(256, 256 + 16 * count, 16)]
    expected = [label(s) for s in row["channels"].split()]
    if len(set(expected)) != 64 or any(names.count(s) != 1 for s in expected):
        raise RuntimeError("unmatched or ambiguous EEG labels")
    positions = [names.index(s) for s in expected]
    service, = set(range(count)) - set(positions)
    start = 256 + 216 * count
    widths = [int(header[i:i + 8]) for i in range(start, start + 8 * count, 8)]
    samples = widths[positions[0]]
    total = records * samples
    stride = 2 * sum(widths)
    if (min(widths) <= 0 or any(widths[j] != 1000 * duration for j in positions)
            or HEADER + records * stride != int(row["bytes"])
            or total - int(row["seconds"]) * 1000 not in (0, 1000) or total < 48000):
        raise RuntimeError("EDF rate, length or size mismatch")
    crop = (total - 48000) // 2
    first, skip = divmod(crop, samples)
    blocks = (skip + 48000 + samples - 1) // samples
    if blocks * samples > 49000 or first + blocks > records:
        raise RuntimeError("out of range")
    return dict(widths=widths, samples=samples, first=first, blocks=blocks, skip=skip,
                offset=HEADER + first * stride, length=blocks * stride, crop=crop, total=total,
                service=service, annotations=names[service] == "edf annotations",
                mode=mode.decode(), positions=positions, target=[names.index("o1"), names.index("o2")])


def decode(body, info):
    data = np.frombuffer(body, dtype="<i2").reshape(info["blocks"], sum(info["widths"]))
    edges = np.r_[0, np.cumsum(info["widths"])]
    if info["mode"] == "EDF+C" and info["annotations"]:
        j = info["service"]
        onsets = []
        for values in data[:, edges[j]:edges[j + 1]]:
            onset, sep, _ = values.tobytes().partition(b"\x14\x14\x00")
            if not sep:
                raise RuntimeError("missing EDF+ timekeeping")
            onsets.append(float(onset))
        if not np.allclose(np.diff(onsets), info["samples"] / 1000, atol=1e-9, rtol=0):
            raise RuntimeError("discontinuous EDF+ times")
    x = np.stack([data[:, edges[j]:edges[j + 1]].reshape(-1) for j in info["target"]])
    return x[:, info["skip"]:info["skip"] + 48000].astype(np.float64)


def verify_response(response, offset, length, size, prior):
    h = response.headers
    expected = f"bytes {offset}-{offset + length - 1}/{size}"
    if (response.status != 206 or h.get("Content-Range") != expected
            or h.get("Content-Length") != str(length) or h.get("Transfer-Encoding")
            or h.get("Content-Encoding", "identity") != "identity"):
        raise RuntimeError("invalid HTTP range or size")
    identity = (h.get("ETag"), h.get("x-amz-version-id"))
    if not identity[0] or identity[0].startswith("W/") or (prior and identity != prior):
        raise RuntimeError("missing or changed object identity")
    return identity


class Transfer:
    """Reserve each range once and log the actual bytes, including incomplete reads."""

    def __init__(self, rows, log):
        self.rows, self.log = rows, log
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.used = set()
        self.reserved = self.payload = self.headers = 0

    def get(self, conn, i, offset, length, prior=None):
        row = self.rows[i]
        part = "signal" if prior else "header"
        key = f"{i:03d}.{part}"
        with self.lock:
            if self.stop.is_set() or key in self.used or self.reserved + length + OVERHEAD > CAP:
                raise RuntimeError("stopped, repeated range or budget limit")
            self.used.add(key)
            self.reserved += length + OVERHEAD
            entry = dict(key=key, path=row["path"], offset=offset, length=length, started=utc(),
                         reserved=self.reserved)
            print(json.dumps(entry), file=self.log)
        body = bytearray()
        header_bytes = 0
        try:
            headers = {"Range": f"bytes={offset}-{offset + length - 1}", "Accept-Encoding": "identity"}
            if prior:
                headers["If-Match"] = prior[0]
            conn.request("GET", "/openneuro.org/ds005385/" + row["path"], headers=headers)
            with conn.getresponse() as res:
                entry.update(status=res.status, content_range=res.headers.get("Content-Range"))
                header_bytes = len(f"HTTP/1.1 {res.status} {res.reason}\r\n\r\n") + sum(
                    len(k) + len(v) + 4 for k, v in res.headers.raw_items())
                if header_bytes > OVERHEAD:
                    raise RuntimeError("HTTP header allowance exceeded")
                identity = verify_response(res, offset, length, int(row["bytes"]), prior)
                entry.update(etag=identity[0], version=identity[1])
                while len(body) < length:
                    chunk = res.read1(length - len(body))
                    if not chunk:
                        raise RuntimeError("short HTTP body")
                    body.extend(chunk)
            return body, identity
        except BaseException:
            self.stop.set()
            raise
        finally:
            if body:
                with (LOCAL / key).open("xb") as f:
                    f.write(body)
            with self.lock:
                self.payload += len(body)
                self.headers += header_bytes
                entry.update(finished=utc(), received=len(body), response_header_bytes=header_bytes,
                             sha256=hashlib.sha256(body).hexdigest())
                print(json.dumps(entry), file=self.log)

    def read(self, i):
        row = self.rows[i]
        conn = http.client.HTTPSConnection("s3.amazonaws.com", timeout=45)
        try:
            header, identity = self.get(conn, i, 0, HEADER)
            info = geometry(header, row)
            data, _ = self.get(conn, i, info["offset"], info["length"], identity)
            x = decode(data, info)
            info.update(index=i, id=row["id"], condition=row["condition"],
                        signal_sha256=hashlib.sha256(x.astype("<i2").tobytes()).hexdigest())
            try:
                info["measurement"] = d.select(*d.band_powers(x, 1000))
            except ValueError as exc:
                if str(exc) not in ("nonfinite_signal", "constant_half", "nonpositive_alpha"):
                    raise
                info["exclude"] = str(exc)
            with (LOCAL / f"{i:03d}.json").open("x") as f:
                json.dump(info, f, allow_nan=False)
            return info
        except BaseException:
            self.stop.set()
            raise
        finally:
            conn.close()


def check_rule(stats, n):
    if n < 2:
        return "insufficient"
    both = [stats[k] for k in ("next", "next_minus_far")]
    if not all(s["lower"] < s["upper"] for s in both):
        return "insufficient"
    return "met" if all(s["upper"] < 0 and s["loo_max"] < 0 for s in both) else "not_met"


def process(transfer):
    seen, values = set(), []
    with ThreadPoolExecutor(max_workers=4) as pool, (LOCAL / "pairs.jsonl").open("x", buffering=1) as out:
        # Confirm the complete first file before allowing more than one request in flight.
        started = time.monotonic()
        first = transfer.read(0)
        print("First R header and signal received and decoded", flush=True)
        write_json(REPORT / "estimate.json", dict(first_record_s=time.monotonic() - started))
        for start in range(0, 128, 4):
            batch = [first] if start == 0 else []
            batch.extend(pool.map(transfer.read, range(max(1, start), start + 4)))
            for record in batch:
                if record["signal_sha256"] in seen:
                    raise RuntimeError("duplicate decoded signal")
                seen.add(record["signal_sha256"])
            for eo, ec in (batch[:2], batch[2:]):
                pair = dict(id=eo["id"], exclusions={r["condition"]: r["exclude"]
                                                    for r in (eo, ec) if "exclude" in r})
                if not pair["exclusions"]:
                    pair["EO"], pair["EC"] = eo["measurement"], ec["measurement"]
                    pair["EC_minus_EO"], pair["delta"] = d.contrasts(pair["EO"], pair["EC"])
                    values.append([pair["delta"][k] for k in d.METRICS])
                print(json.dumps(pair, allow_nan=False), file=out)
            if (start + 4) % 32 == 0:
                print(start + 4, "R files processed", flush=True)
    stats = {}
    if len(values) >= 2:
        stats, draws = d.bootstrap(np.array(values))
        with (LOCAL / "bootstrap.npy").open("xb") as f:
            np.save(f, draws, allow_pickle=False)
    return dict(n=len(values), excluded=64 - len(values), processed=len(seen), statistics_dB=stats,
                rule=check_rule(stats, len(values)), bootstrap_columns=d.METRICS,
                channel_order=d.CHANNEL_PAIR, alpha_db_columns=["same", "next"], block_index_base=0)


def main():
    begin = time.monotonic()
    signal.alarm(1200)
    if REPORT.exists() or LOCAL.exists():
        raise RuntimeError("r01 already reserved")
    REPORT.mkdir()
    write_json(REPORT / "STARTED", dict(stage="R", run="r01", utc=utc()))
    LOCAL.mkdir(mode=0o700)
    result = dict(stage="R", run="r01", technical=False, rule="unavailable", deviations=[],
                  whole_edf_sha256_verified=False)
    with (LOCAL / "access.jsonl").open("x", buffering=1) as log:
        transfer = Transfer([], log)
        try:
            transfer.rows = manifest()
            print("R allowlist and state verified, starting one-time access", flush=True)
            result.update(process(transfer), technical=True)
        except BaseException as exc:
            transfer.stop.set()
            result.update(error=type(exc).__name__)
            if isinstance(exc, RuntimeError):
                result.update(reason=str(exc))
            with (LOCAL / "failure.txt").open("x") as f:
                print(repr(exc), file=f)
            raise SystemExit("Single R access stopped. See results.json and local failure.txt") from None
        finally:
            result.update(reserved_http_bytes=transfer.reserved, response_body_bytes=transfer.payload,
                          estimated_response_header_bytes=transfer.headers, requests_reserved=len(transfer.used),
                          outputs_sha256={p.name: sha(p) for p in sorted(LOCAL.iterdir())
                                          if p.suffix not in (".header", ".signal")},
                          finished_utc=utc(), elapsed_s=time.monotonic() - begin)
            write_json(REPORT / "results.json", result)


if __name__ == "__main__":
    main()
