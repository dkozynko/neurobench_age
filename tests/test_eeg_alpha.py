"""Synthetic controls for the D alpha-window calculation. No dataset access."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_eeg_alpha as alpha


def test_spectra_and_disjoint_halves():
    x = np.random.default_rng(42).standard_normal((2, 12, 2, 320))
    scores, db = alpha.band_powers(x, 160)
    window = np.hanning(321)[:-1]
    fft = np.fft.rfft((x - x.mean(axis=-1, keepdims=True)) * window)
    power = 2 * abs(fft)**2 / (320 * np.sum(window**2))
    np.testing.assert_allclose(scores["A"], power[:, :, 0, 4:61].sum(axis=-1))
    np.testing.assert_allclose(scores["B"], power[:, :, 0, 4:14].sum(axis=-1)
                               + power[:, :, 0, 27:61].sum(axis=-1))
    np.testing.assert_allclose(db, 10 * np.log10(power[..., 16:25].sum(axis=-1)))
    x[:, :, 1] = 3 * np.sin(2 * np.pi * 10 * np.arange(320) / 160)
    changed, second = alpha.band_powers(x, 160)
    for k in scores:
        np.testing.assert_array_equal(changed[k], scores[k])
    np.testing.assert_array_equal(second[:, :, 0], db[:, :, 0])
    np.testing.assert_allclose(second[:, :, 1], 10 * np.log10(4.5))


def test_rank_ties_channels_shift_and_contrast_sign():
    db = np.arange(48).reshape(2, 12, 2)
    scores = {"A": np.zeros((2, 12)), "B": np.array([np.arange(12)[::-1], np.arange(12)])}
    eo = alpha.select(scores, np.zeros_like(db))
    ec = alpha.select(scores, db)
    assert ec["O1"]["A"]["selected"] == list(range(6))
    assert ec["O1"]["B"]["selected"] == list(range(11, 5, -1))
    assert ec["O1"]["intersection"] == [] and ec["O2"]["intersection"] == list(range(6))
    assert ec["O1"]["A"]["same"] == 5 and ec["O1"]["A"]["next"] == 6
    assert ec["O1"]["A"]["far"] == 18 and ec["O1"]["B"]["far"] == 6
    _, delta = alpha.contrasts(eo, ec)
    assert delta == {"same": -6, "next": -6, "far": 6, "next_minus_far": -12}


def test_invariant_to_offsets_and_nonzero_scales_per_channel_and_condition():
    x = np.random.default_rng(7).normal(size=(2, 2, 7680))
    y = x * np.array([[3., -0.5], [-2., 4.]])[:, :, None] + np.arange(4).reshape(2, 2, 1)

    def measure(pair):
        return [alpha.select(*alpha.band_powers(run, 160)) for run in pair]

    a, b = measure(x), measure(y)
    for left, right in zip(a, b):
        for channel in ("O1", "O2"):
            for key in ("A", "B"):
                assert left[channel][key]["selected"] == right[channel][key]["selected"]
    np.testing.assert_allclose(list(alpha.contrasts(*a)[1].values()),
                               list(alpha.contrasts(*b)[1].values()), atol=1e-12)


def test_rejected_halves():
    x = np.random.default_rng(5).normal(size=(2, 7680))
    x[1, -320:] = np.nan
    with pytest.raises(ValueError, match="nonfinite_signal"):
        alpha.band_powers(x, 160)
    x[1, -320:] = 0.0
    with pytest.raises(ValueError, match="constant_half"):
        alpha.band_powers(x, 160)
    x[1, -2:] = [1e-190, -1e-190]
    with pytest.raises(ValueError, match="nonpositive_alpha"):
        alpha.band_powers(x, 160)


def test_allowlist_and_pairing(monkeypatch):
    monkeypatch.setattr(alpha, "IDS", ("synthetic",))
    rows = [dict(id="synthetic", condition=cond, run=run, path=f"synthetic/synthetic{run}.edf",
                 bytes=alpha.TOTAL // 2, edf_sha256=run) for run, cond in (("R01", "EO"), ("R02", "EC"))]
    alpha.check_rows(rows, set())
    with pytest.raises(RuntimeError, match="overlap"):
        alpha.check_rows(rows, {"synthetic"})
    with pytest.raises(RuntimeError, match="pairing"):
        alpha.check_rows(rows[::-1], set())
    rows[0]["path"] = "elsewhere.edf"
    with pytest.raises(RuntimeError, match="allowlist"):
        alpha.check_rows(rows, set())


def test_paired_bootstrap_and_loo():
    x = np.array([[1., 2., 3.], [2., 4., 6.], [3., 6., 9.]])
    stats, draws = alpha.bootstrap(x)
    np.testing.assert_allclose(draws[:, 1], 2 * draws[:, 0])
    np.testing.assert_allclose(draws[:, 2], 3 * draws[:, 0])
    assert stats["next"]["loo_min"] == 1.5 and stats["next"]["loo_max"] == 2.5
