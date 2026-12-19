"""Synthetic controls for d02. No EDF or participant metadata access."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_eeg_peak as peak


def test_spectra_and_scale():
    x = np.random.default_rng(42).standard_normal((2, 12, 640))
    expected = abs(np.fft.rfft((x - x.mean(axis=-1, keepdims=True)) * np.hanning(641)[:-1])) ** 2
    observed = peak.spectra(x.reshape(2, -1), 160)
    np.testing.assert_allclose(observed, expected[..., 28:53], atol=1e-10)
    y = x * np.array([3, -0.5])[:, None, None] + np.array([5, -12])[:, None, None]
    np.testing.assert_array_equal(peak.peak_hz(observed), peak.peak_hz(peak.spectra(y.reshape(2, -1), 160)))


def test_partitions_ties_edges_and_tolerance():
    p = np.zeros((2, 12, 25))
    p[:, :6, 0] = 1
    p[:, 6:, -1] = 1
    np.testing.assert_array_equal(peak.peak_hz(p), [7, 7, 7, 13])
    q = p[:, [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]]
    np.testing.assert_array_equal(peak.peak_hz(q), [7, 13, 7, 7])
    np.testing.assert_array_equal(peak.agreement(np.array([7.25, 7, 12.5, 13])), [1, 0])
    # A single large window dominates unless windows are incorrectly normalized first.
    p[:, 0, 8] = 20
    np.testing.assert_array_equal(peak.peak_hz(p), [9, 7, 9, 13])
    p[0] = 0
    p[0, :, 3] = 100
    p[1] = 0
    p[1, :, 0] = 1
    np.testing.assert_array_equal(peak.peak_hz(p), [7] * 4)


def test_qc():
    x = np.random.default_rng(11).normal(size=(2, 7680))
    with pytest.raises(ValueError, match="incomplete_crop"):
        peak.spectra(x[:, :-1], 160)
    x[1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite_signal"):
        peak.spectra(x, 160)
    x[1, :640] = 1.
    with pytest.raises(ValueError, match="constant_window"):
        peak.spectra(x, 160)
    p = np.ones((2, 12, 25))
    p[1, 1::2] = 0
    with pytest.raises(ValueError, match="zero_denominator"):
        peak.peak_hz(p)


def test_surrogates_preserve_auto_and_cross_spectra_and_stream_order():
    x = np.random.default_rng(9).normal(size=(2, 48 * 40))
    rng = np.random.default_rng([2026121904, 0, 3])
    y = peak.random_phases(x, rng, 3)
    a, b = np.fft.rfft(x), np.fft.rfft(y)
    for z in b:
        np.testing.assert_allclose(abs(a) ** 2, abs(z) ** 2, atol=1e-10)
        np.testing.assert_allclose(a[0] * a[1].conj(), z[0] * z[1].conj(), atol=1e-10)
        np.testing.assert_allclose(a[:, [0, -1]], z[:, [0, -1]], atol=1e-10)
    assert not np.allclose(y[0], y[1])
    rng = np.random.default_rng([2026121904, 0, 3])
    deltas = []
    for _ in range(399):
        z = a.copy()
        z[:, 1:-1] *= np.exp(2j * np.pi * rng.random(a.shape[-1] - 2))
        pair = peak.agreement(peak.peak_hz(peak.spectra(np.fft.irfft(z), 40)))
        deltas.append(pair[0] - pair[1])
    np.testing.assert_array_equal(peak.surrogate_delta(x, 40, 3), deltas)


def test_paired_bootstrap_and_monte_carlo_error():
    hz = np.array([[8, 8, 8, 10], [8, 8, 9, 9], [9, 10, 9, 9]])
    null = np.zeros((3, 399), dtype=int)
    null[0, :199] = 1
    result, draws = peak.summarize(hz, null, 2026121905)
    assert result["pairs"] == dict(A0_B0=0, A0_B1=1, A1_B0=1, A1_B1=1)
    np.testing.assert_allclose(result["mc_se"], np.std(null[0], ddof=1) / np.sqrt(399) / 3)
    np.testing.assert_allclose(draws[:, 2], draws[:, 0] - draws[:, 1])
    ix = np.random.default_rng(2026121905).integers(3, size=(9999, 3))
    c = np.array([1 - 199 / 399, 0, -1])
    np.testing.assert_allclose(draws[:, 3], c[ix].mean(axis=1), atol=1e-15)
    stats = result["statistics"]["C"]
    assert stats["loo_min"] == -0.5 and stats["loo_max"] == 100 / 399
    for n in (0, 1):
        summary, draws = peak.summarize(hz[:n], null[:n], 1)
        assert not summary["criterion_met"] and draws is None


def test_strict_decision_boundaries():
    stats = {k: dict(lower=0.25, upper=0.5, loo_min=0.1) for k in ("delta", "C")}
    assert peak.criterion(2, stats, 0.1)
    assert not peak.criterion(1, stats, 0.1)
    for k in stats:
        for field, value in (("lower", 0 if k == "delta" else 1.96 * 0.1), ("upper", 0.25), ("loo_min", 0)):
            changed = {**stats, k: {**stats[k], field: value}}
            assert not peak.criterion(2, changed, 0.1)


def test_only_D_EC_allowed(monkeypatch, tmp_path):
    monkeypatch.setattr(peak, "IDS", ("synthetic",))
    row = dict(id="synthetic", condition="EC", run="R02", path="synthetic/syntheticR02.edf",
               bytes=42, edf_sha256="unique")
    split = dict(exact_ID_overlap=0, exact_duplicate_EDF_hashes=0, manifests={"D": {"full_bytes": 42}})
    peak.check_rows([row], split)
    for field, value in (("path", "../elsewhere"), ("run", "R01"), ("condition", "EO"), ("id", "reserved")):
        with pytest.raises(RuntimeError, match="allowlist"):
            peak.check_rows([{**row, field: value}], split)
    with pytest.raises(RuntimeError, match="Overlap"):
        peak.check_rows([row], dict(split, exact_ID_overlap=1))
    monkeypatch.setattr(peak, "REPORT", tmp_path)
    with pytest.raises(RuntimeError, match="reserved"):
        peak.main()
