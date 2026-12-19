"""Synthetic EDF+ through the real reference-audit feature path. No regression fits."""

import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eeg_reference_audit import CHANNELS, H, HELMERT, LAYOUTS, T, operators
from run_eeg_reference import covariance, preprocess, read_edf


def _synthetic_run(path, digital):
    # Shuffled channel order, mixed case, trailing dots, 0.1 µV/count and alternating DC offsets.
    order = np.random.default_rng(42).permutation(64)
    labels = [CHANNELS[i].swapcase() + ".." for i in order]
    fields = [
        (16, labels, "EDF Annotations"), (80, [""] * 64, ""), (8, ["uV"] * 64, ""),
        (8, [f"{-3276.8 + i % 2:.1f}" for i in order], "-1"),
        (8, [f"{3276.7 + i % 2:.1f}" for i in order], "1"),
        (8, ["-32768"] * 64, "-32768"), (8, ["32767"] * 64, "32767"),
        (80, [""] * 64, ""), (8, ["160"] * 64, "16"), (32, [""] * 64, ""),
    ]
    header = (f"{'0':8}{'X X X X':80}{'Startdate 01-JAN-2026 X X X':80}"
              f"01.01.2600.00.00{256 * 66:<8}{'EDF+C':44}{61:<8}{1:<8}{65:<4}")
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        for width, channels, annotation in fields:
            stream.write("".join(v.ljust(width) for v in [*channels, annotation]).encode("ascii"))
        for second, record in enumerate(digital[order].reshape(64, 61, 160).transpose(1, 0, 2)):
            stream.write(record.astype("<i2").tobytes())
            stream.write(f"+{second}\x14\x14\x00".encode("ascii").ljust(32, b"\x00"))

    raw, _ = read_edf(path)
    assert raw.dtype == np.float64
    expected = digital * 0.1 + (np.arange(64) % 2)[:, None]
    np.testing.assert_allclose(raw, expected, atol=1e-10, rtol=0)
    return preprocess(raw)


def test_edf_reference_controls(tmp_path):
    path = tmp_path / "synthetic.edf"
    rng = np.random.default_rng(43)
    digital = rng.integers(-500, 501, size=(64, 61 * 160))
    x = _synthetic_run(path, digital)
    sos = butter(4, [1, 30], btype="bandpass", fs=160, output="sos")
    raw = digital * 0.1 + (np.arange(64) % 2)[:, None]
    middle = sosfiltfilt(sos, raw)[:, 1040:8720]
    np.testing.assert_allclose(x, middle - middle.mean(axis=1, keepdims=True), atol=1e-9, rtol=0)
    s = covariance(x)
    np.testing.assert_array_equal(s, s.T)
    np.testing.assert_allclose(s, x @ x.T / 7680, atol=1e-10, rtol=0)

    shifted = digital.copy()
    shifted[H] += rng.integers(-300, 301, size=digital.shape[1])
    shifted_x = _synthetic_run(path, shifted)
    np.testing.assert_allclose(T @ shifted_x, T @ x, atol=1e-9, rtol=0)
    car = x - x.mean(axis=0)
    for layout in LAYOUTS:
        replacement = rng.integers(-500, 501, size=digital.shape)
        replacement[list(layout)] = digital[list(layout)]
        replaced_x = _synthetic_run(path, replacement)
        for j in layout:
            v = [k for k in layout if k != j]
            a, b, c = operators(layout, j)
            for op in (a, b):
                np.testing.assert_allclose(op @ replaced_x, op @ x, atol=1e-10, rtol=0)
                np.testing.assert_allclose(op @ shifted_x, op @ x, atol=1e-10, rtol=0)
            assert not np.allclose(c @ shifted_x, c @ x)
            omitted = replaced_x.copy()
            omitted[j] = replaced_x[H[0]]
            np.testing.assert_allclose(a @ omitted, a @ x, atol=1e-10, rtol=0)
            triple = car[v] - car[v].mean(axis=0)
            np.testing.assert_allclose(a @ x, HELMERT @ triple, atol=1e-10, rtol=0)
            np.testing.assert_allclose(b[-1] @ x, x[j] - x[v].mean(axis=0), atol=1e-10, rtol=0)
            np.testing.assert_allclose(c[-1] @ x, -car[v].mean(axis=0), atol=1e-10, rtol=0)
