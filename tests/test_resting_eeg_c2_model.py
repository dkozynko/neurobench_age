import csv

import numpy as np
import pytest

from scripts.resting_eeg_features import covariance
from scripts.run_resting_eeg_c2 import negative_control, paired_intervals, run, tangent, target_split


def test_covariance_uses_microvolts_and_removes_common_reference():
    t = np.arange(30 * 500) / 500
    data = np.array([4 * np.sin(2 * np.pi * freq * t) for freq in range(6, 14)])
    cov, epochs = covariance(data, 500)
    assert epochs == 3 and np.linalg.eigvalsh(cov).min() > 0
    rereferenced, _ = covariance(data + 5 * np.cos(2 * np.pi * 9 * t), 500)
    np.testing.assert_allclose(rereferenced, cov, atol=1e-10)
    scaled, _ = covariance(data * 2, 500)
    np.testing.assert_allclose(scaled, 4 * cov)
    with_dc, kept = covariance(data + np.arange(8)[:, None] * 1300, 500)
    assert kept == 3
    np.testing.assert_allclose(with_dc, cov, atol=1e-10)
    with pytest.raises(ValueError, match="fewer_than_two_clean_epochs"):
        covariance(np.zeros_like(data), 500)


def test_tangent_identity_and_isometry():
    cov = np.diag(np.arange(1, 8))
    np.testing.assert_allclose(tangent(cov[None], cov), 0, atol=1e-14)
    mixed = cov.astype(float)
    mixed[0, 1] = mixed[1, 0] = 0.3
    expected = np.linalg.norm(np.log(np.linalg.eigvalsh(mixed)))
    np.testing.assert_allclose(np.linalg.norm(tangent(mixed[None], np.eye(7))), expected)


def test_paired_metric_and_age_control_on_known_labels():
    y = np.array([0, 0, 1, 1])
    baseline = np.array([0, 0, 0, 0])
    assert paired_intervals(y, baseline, y) == [[0.5, 0.5], [1, 1], [0.5, 0.5]]
    age = np.array(["young", "young", "old", "old"])
    control = negative_control(y, age, y, 1)
    assert control["one_sided_p"] == 1
    assert control["null_central_95pct_BA"] == [1, 1]


def test_evaluate_synthetic_participants_ignores_calibration_labels_and_blocks_copies(tmp_path):
    rng = np.random.default_rng(4)
    for domain, n in (("hbn", 40), ("lemon", 152)):
        folder = tmp_path / domain
        folder.mkdir()
        ids = np.array([f"{domain}-{i:03d}" for i in range(n)])
        hashes = np.array([f"hash-{i}" for i in ids])
        a = rng.normal(size=(n, 7, 7))
        covs = np.eye(7) + a @ a.transpose(0, 2, 1)
        np.savez(folder / "cohort.npz", ids=ids, covs=covs, signal_hashes=hashes)
        calibration = set(target_split(ids)[0]) if domain == "lemon" else set()
        with (folder / "labels.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "sex", "age"))
            for i in reversed(range(n)):
                if i in calibration:
                    writer.writerow((ids[i], "hidden", "hidden"))
                else:
                    writer.writerow((ids[i], ["M", "F"][i % 2], ["20-25", "65-70"][i % 3 == 2]))
    result = run(tmp_path)
    assert result["independent_people"] == {"HBN_source": 40, "LEMON_calibration": 40, "LEMON_test": 112}
    assert result["primary"]["estimate"] is not None
    assert sum(result["test_class_counts"].values()) == 112
    b0, b1 = [result[key]["balanced_accuracy"] for key in ("source_only", "adapted")]
    assert result["primary"]["estimate"] == b1 - b0
    # A cross-domain decoded copy must stop the run before any source fit.
    hashes[0] = "hash-hbn-000"
    np.savez(folder / "cohort.npz", ids=ids, covs=covs, signal_hashes=hashes)
    invalid = run(tmp_path)
    assert invalid["decision"] == "невизначено"
    assert "overlap" in invalid["decision_reason"]
    assert "within_source_oof" not in invalid
