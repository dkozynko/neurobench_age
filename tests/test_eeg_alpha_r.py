"""Synthetic, offline controls for the single Dortmund R access."""
import io
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_eeg_alpha_r as r

NAMES = ["O1", "O2"] + [f"C{i}" for i in range(62)]


def synthetic(seconds, mode):
    row = dict(channels=" ".join(NAMES), seconds=180, bytes=r.HEADER + 130000 * seconds)
    header = bytearray(b" " * r.HEADER)
    header[:1] = b"0"
    header[184:256] = f"{r.HEADER:<8}{mode:44}{seconds:<8}{1:<8}{65:<4}".encode()
    extra = "EDF Annotations" if mode == "EDF+C" else "Status"
    labels = [*NAMES[2:], "EEG O2-REF", "o1", extra]
    header[256:256 + 65 * 16] = "".join(s.ljust(16) for s in labels).encode()
    header[256 + 65 * 216:256 + 65 * 224] = b"1000    " * 65
    return row, header


@pytest.mark.parametrize("seconds,mode", [(180, ""), (181, "EDF+C")])
def test_edf_center_reordering_and_continuity(seconds, mode):
    row, header = synthetic(seconds, mode)
    info = r.geometry(header, row)
    assert info["target"] == [63, 62] and info["service"] == 64
    assert info["offset"] == r.HEADER + 66 * 130000
    assert info["length"] == (48 + seconds % 2) * 130000
    assert info["skip"] == (seconds % 2) * 500
    data = np.zeros((info["blocks"], 65, 1000), dtype="<i2")
    data[:, 63] = np.arange(data.shape[0] * 1000).reshape(-1, 1000) - 24000
    data[:, 62] = -321
    if mode:
        for i, block in enumerate(data):
            block[64].view("u1")[:6] = list(f"+{i:02}\x14\x14\x00".encode())
    x = r.decode(data.tobytes(), info)
    assert x.dtype == np.float64 and x.shape == (2, 48000)
    np.testing.assert_array_equal(x[0], np.arange(48000) + info["skip"] - 24000)
    np.testing.assert_array_equal(x[1], -321)
    if mode:
        data[4, 64] = data[3, 64]
        with pytest.raises(RuntimeError, match="discontinuous"):
            r.decode(data.tobytes(), info)


def test_wrong_labels_rate_and_discontinuity():
    row, header = synthetic(180, "")
    with pytest.raises(RuntimeError, match="unmatched"):
        r.geometry(header.replace(b"o1 ", b"O2 "), row)
    with pytest.raises(RuntimeError, match="rate"):
        r.geometry(header.replace(b"1000 ", b"0999 ", 1), row)
    with pytest.raises(RuntimeError, match="discontinuous"):
        r.geometry(synthetic(180, "EDF+D")[1], row)


def test_http_ranges_identity_limit_no_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "LOCAL", tmp_path)
    transfer = r.Transfer([dict(path="synthetic", bytes=11)], io.StringIO())
    conn = Mock()
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(
        b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/11\r\n"
        b"Content-Length: 4\r\nETag: \"A\"\r\nx-amz-version-id: 1\r\n\r\nTEST")
    res = r.http.client.HTTPResponse(sock)
    res.begin()
    conn.getresponse.return_value = res
    data, identity = transfer.get(conn, 0, 0, 4)
    assert data == b"TEST" and identity == ('"A"', "1")
    assert transfer.payload == 4 and transfer.reserved == r.OVERHEAD + 4
    with pytest.raises(RuntimeError, match="repeated"):
        transfer.get(conn, 0, 0, 4)
    with pytest.raises(RuntimeError, match="budget"):
        transfer.get(conn, 0, 4, r.CAP, identity)
    assert conn.request.call_count == 1
    with pytest.raises(RuntimeError, match="identity"):
        r.verify_response(res, 0, 4, 11, ('"A"', "2"))
    with pytest.raises(RuntimeError, match="range"):
        r.verify_response(res, 0, 4, 12, identity)
    res.status = 200
    with pytest.raises(RuntimeError, match="range"):
        r.verify_response(res, 0, 4, 11, identity)
    assert 128 * (r.HEADER + 49 * 130000 + 2 * r.OVERHEAD) <= r.CAP


def test_only_r_paths():
    roles = [dict(id=f"synthetic{i}", role="R") for i in range(64)]
    rows = []
    for role in roles:
        sid = role["id"]
        for cond, task in (("EO", "EyesOpen"), ("EC", "EyesClosed")):
            path = f"{sid}/ses-1/eeg/{sid}_ses-1_task-{task}_acq-pre_eeg.edf"
            rows.append(dict(synthetic(180, "")[0], id=sid, fs=1000, condition=cond, path=path, edf_sha256=path))
    r.check_rows(rows, roles)
    with pytest.raises(RuntimeError, match="overlap"):
        r.check_rows(rows, roles + [dict(role="T", id=roles[0]["id"])])
    rows[0]["path"] = "elsewhere"
    with pytest.raises(RuntimeError, match="permitted"):
        r.check_rows(rows, roles)


def test_1000_hz_selection_and_qc():
    x = np.random.default_rng(42).standard_normal((2, 12, 2, 2000))
    x[:, :, 1] = np.sin(np.arange(2000) * (2 * np.pi * 10 / 1000))
    scores, db = r.d.band_powers(x, 1000)
    np.testing.assert_allclose(db[:, :, 1], 10 * np.log10(0.5))
    a = r.d.select(scores, db)
    x[:, :, 1] *= 3
    b = r.d.select(*r.d.band_powers(x, 1000))
    for channel in r.d.CHANNEL_PAIR:
        for k in ("A", "B"):
            assert a[channel][k]["selected"] == b[channel][k]["selected"]
    _, delta = r.d.contrasts(a, b)
    np.testing.assert_allclose(list(delta.values()), 0, atol=1e-12)
    y = -2 * x + 123.5
    _, new = r.d.contrasts(a, r.d.select(*r.d.band_powers(y, 1000)))
    np.testing.assert_allclose(list(new.values()), list(delta.values()), atol=1e-12)
    x[1, 11, 0] = 123
    with pytest.raises(ValueError, match="constant_half"):
        r.d.band_powers(x, 1000)


def test_decision_strict_boundaries():
    stats = {k: dict(lower=-2., upper=-1., loo_max=-0.1) for k in ("next", "next_minus_far")}
    assert r.check_rule(stats, 1) == "insufficient"
    assert r.check_rule(stats, 2) == "met"
    for k in stats:
        for key in ("upper", "loo_max"):
            assert r.check_rule({**stats, k: {**stats[k], key: 0.}}, 64) == "not_met"
        assert r.check_rule({**stats, k: {**stats[k], "upper": -2.}}, 64) == "insufficient"
