"""Verify the released diagnostic tables without fitting any further models."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "docs/research/resting_eeg"
DIAGNOSTIC = PILOT / "pilot_c2_lemon_diagnostic"


def rows(filename):
    with (DIAGNOSTIC / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_observed_predictions_and_role_memberships():
    manifest = rows("participant_manifest.csv")
    oof = rows("oof_predictions.csv")
    ids = [row["participant_id"] for row in manifest]
    assert ids == sorted(set(ids)) and len(ids) == 213
    assert ids == [row["participant_id"] for row in oof]
    assert [row["true_label"] for row in manifest] == [row["true_label"] for row in oof]
    old = json.loads((PILOT / "pilot/metrics.json").read_text())
    for role in ("LEMON_test", "LEMON_calibration"):
        members = [r["participant_id"] for r in manifest if r["original_c2_role"] == role]
        assert len(members) == old["independent_people"][role]
        assert hashlib.sha256("\n".join(members).encode()).hexdigest() == old["role_id_sha256"][role]
    table = Counter((row["age_category"], row["true_label"]) for row in manifest)
    for group in rows("age_by_sex.csv"):
        assert [int(group[label]) for label in ("F", "M")] == [table[group["age_category"], k] for k in ("F", "M")]

    y = np.array([r["true_label"] == "F" for r in oof])
    expected_fold = np.zeros(len(ids), dtype=int)
    for k, (train, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=20261201).split(ids, y), 1):
        assert not {ids[i] for i in train}.intersection(ids[i] for i in valid)
        expected_fold[valid] = k
    np.testing.assert_array_equal(expected_fold, [int(r["observed_fold"]) for r in manifest])
    np.testing.assert_array_equal(expected_fold, [int(r["fold"]) for r in oof])

    prob = np.array([float(r["probability_F"]) for r in oof])
    assert np.all((0 <= prob) & (prob <= 1))
    pred = prob >= 0.5
    np.testing.assert_array_equal(pred, [r["predicted_label"] == "F" for r in oof])
    observed = json.loads((DIAGNOSTIC / "metrics.json").read_text())["pooled_oof"]
    matrix = np.array([[np.sum((y == truth) & (pred == guess)) for guess in (False, True)] for truth in (False, True)])
    assert matrix.sum() == len(oof)
    np.testing.assert_array_equal(matrix, observed["confusion_true_by_predicted_M_F"])
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    np.testing.assert_allclose(recalls, [observed["recall_M"], observed["recall_F"]])
    np.testing.assert_allclose(recalls.mean(), observed["balanced_accuracy"])
    ranks = prob[y, None] - prob[~y]
    np.testing.assert_allclose(((ranks > 0) + 0.5 * (ranks == 0)).mean(), observed["auc"])


def test_complete_permutation_tail_and_reported_null():
    metrics = json.loads((DIAGNOSTIC / "metrics.json").read_text())
    scores = rows("permutation_scores.csv")
    assert [int(r["permutation"]) for r in scores] == list(range(1, 1000))
    m, f = metrics["class_counts"]["M"], metrics["class_counts"]["F"]
    numerators = np.array([int(r["ba_numerator"]) for r in scores])
    assert {int(r["ba_denominator"]) for r in scores} == {2 * m * f}
    null = numerators / (2 * m * f)
    np.testing.assert_array_equal(null, [float(r["balanced_accuracy"]) for r in scores])
    matrix = metrics["pooled_oof"]["confusion_true_by_predicted_M_F"]
    observed_num = matrix[0][0] * f + matrix[1][1] * m
    count = int((numerators >= observed_num).sum())
    expected = metrics["permutation_null"]
    assert count == expected["tail_greater_or_equal"]
    assert (count + 1) / 1000 == expected["one_sided_p_plus_one"]
    np.testing.assert_allclose(null.mean(), expected["mean_BA"])
    for q, actual in expected["quantiles_linear"].items():
        np.testing.assert_allclose(np.quantile(null, float(q), method="linear"), actual)
