"""Reproduce the two C2 external arms, then audit fixed scores on the original LEMON test."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from audit_lemon_diagnostic import keyed_rows
from plot_c2_transfer_scores import plot
from run_lemon_diagnostic import sha256, utc_now, write_json
from run_resting_eeg_c2 import (
    ROOT, class_counts, describe_arm, fit_source, label_subset, load_cohort, tangent, target_split,
)


RESEARCH = ROOT / "docs/research/resting_eeg"
AUDIT = RESEARCH / "pilot_c2_transfer_score_audit"
ARMS = ("source_only", "adapted")


def reproduce(work, output, config):
    old = json.loads((RESEARCH / "pilot/metrics.json").read_text())
    hids, hhash, source = load_cohort(work / "hbn/cohort.npz")
    lids, lhash, target = load_cohort(work / "lemon/cohort.npz")
    if set(hids) & set(lids) or set(hhash) & set(lhash):
        raise ValueError("Participant ID or decoded signal repeated across cohorts")
    cal, test = target_split(lids)
    roles = {"HBN_source": hids, "LEMON_calibration": lids[cal], "LEMON_test": lids[test]}
    sizes = {k: len(ids) for k, ids in roles.items()}
    digests = {k: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() for k, ids in roles.items()}
    if (sizes != config["roles"] or sizes != old["independent_people"] or digests != old["role_id_sha256"]
            or not np.array_equal(np.sort(np.r_[cal, test]), np.arange(len(lids)))):
        raise ValueError("C2 participant partition mismatch")

    y_train, _ = label_subset(work / "hbn/labels.csv", hids, target=False)
    reference, model = fit_source(source, y_train)
    if model.classes_.tolist() != [0, 1] or model[0].n_samples_seen_ != len(source):
        raise ValueError("Unexpected class order or scaler sample count")
    z, scores, probabilities, predictions = {}, {}, {}, {}
    tolerance = config["reproduction_atol"]
    for arm, center in zip(ARMS, (reference, target[cal].mean(axis=0)), strict=True):
        x = tangent(target[test], center)
        z[arm] = model[0].transform(x)
        scores[arm] = model.decision_function(x)
        probabilities[arm] = model.predict_proba(x)[:, 1]
        predictions[arm] = probabilities[arm] >= config["threshold_probability_F"]
        np.testing.assert_allclose(scores[arm], z[arm] @ model[-1].coef_[0] + model[-1].intercept_[0],
                                   atol=tolerance, rtol=0)
        np.testing.assert_allclose(probabilities[arm], expit(scores[arm]), atol=tolerance, rtol=0)
        np.testing.assert_array_equal(predictions[arm], scores[arm] >= 0)

    # Join the target labels only after both predictions have been made.
    ids = lids[test]
    y, _ = label_subset(work / "lemon/labels.csv", ids, target=True)
    metadata = keyed_rows(work / "lemon/labels.csv", "id")
    manifest = keyed_rows(RESEARCH / "pilot_c2_lemon_diagnostic/participant_manifest.csv", "participant_id")
    for sid, label in zip(ids, y, strict=True):
        row = manifest[sid]
        if (row["original_c2_role"], row["true_label"], row["age_category"]) != (
                "LEMON_test", "MF"[label], metadata[sid]["age"]):
            raise ValueError("LEMON label, age category or role disagrees with participant manifest")

    source_ok = predictions["source_only"] == y
    adapted_ok = predictions["adapted"] == y
    observed = {
        "independent_people": sizes, "role_id_sha256": digests,
        "source_class_counts": class_counts(y_train), "test_class_counts": class_counts(y),
        "paired_discordance": {
            name: {"only_adapted_correct": int(np.sum((y == k) & adapted_ok & ~source_ok)),
                   "only_source_only_correct": int(np.sum((y == k) & source_ok & ~adapted_ok))}
            for k, name in enumerate("MF")
        },
    }
    expected = {key: old[key] for key in observed}
    discrete_match = observed == expected
    errors = {}
    for arm in ARMS:
        observed[arm] = describe_arm(y, probabilities[arm])
        expected[arm] = {key: old[arm][key] for key in observed[arm]}
        matrix = "confusion_true_by_predicted_M_F"
        discrete_match &= observed[arm][matrix] == expected[arm][matrix]
        errors[arm] = {key: abs(observed[arm][key] - expected[arm][key]) for key in ("balanced_accuracy", "auc")}
    passed = discrete_match and all(e <= tolerance for arm in errors.values() for e in arm.values())
    write_json(output / "reproduction_checks.json", {
        "checked_utc": utc_now(), "passed": passed, "discrete_exact": discrete_match,
        "atol": tolerance, "rtol": 0, "absolute_errors": errors, "expected": expected, "observed": observed,
        "manifest_matches": len(ids), "verified_score_probability_and_threshold": True,
    })
    if not passed:
        raise ValueError("External C2 results differ. See reproduction_checks.json. No bootstrap performed.")
    print("C2 reproduction passed. Absolute errors:", errors, flush=True)

    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        columns = [f"{arm}_{field}" for arm in ARMS for field in ("score", "probability_F", "predicted_label")]
        writer.writerow(["participant_id", "original_role", "true_label", "age_category", *columns])
        for i, sid in enumerate(ids):
            row = [sid, "LEMON_test", "MF"[y[i]], metadata[sid]["age"]]
            for arm in ARMS:
                row.extend([scores[arm][i], probabilities[arm][i], "F" if predictions[arm][i] else "M"])
            writer.writerow(row)

    means, points = {}, {}
    for arm in ARMS:
        s = scores[arm]
        mean_f, mean_m = s[y == 1].mean(), s[y == 0].mean()
        projected = model[-1].coef_[0] @ (z[arm][y == 1].mean(0) - z[arm][y == 0].mean(0))
        d = mean_f - mean_m
        np.testing.assert_allclose(d, projected, atol=tolerance, rtol=0)
        means[arm] = {"F": mean_f, "M": mean_m, "D_from_scores": d, "D_from_projection": projected,
                      "absolute_error": abs(projected - d)}
        points[arm + "_auc"] = observed[arm]["auc"]
        points[arm + "_D"] = d
    means["delta"] = {k: means["adapted"][k] - means["source_only"][k] for k in ("F", "M")}
    for key in ("auc", "D"):
        points["delta_" + key] = points["adapted_" + key] - points["source_only_" + key]
    return y, probabilities, scores, means, points


def bootstrap(y, probabilities, scores, settings):
    rng = np.random.default_rng(settings["seed"])
    m, f = (np.flatnonzero(y == label) for label in (0, 1))
    mi = rng.choice(m, size=(settings["draws"], len(m)), replace=True)
    fi = rng.choice(f, size=(settings["draws"], len(f)), replace=True)
    draws = {}
    for arm in ARMS:
        p = probabilities[arm]
        # Rank sum for F, giving half credit to tied F/M pairs.
        ranks = rankdata(np.concatenate((p[mi], p[fi]), axis=1), method="average", axis=1)
        u = ranks[:, len(m):].sum(axis=1) - len(f) * (len(f) + 1) / 2
        draws[arm + "_auc"] = u / (len(m) * len(f))
        draws[arm + "_D"] = scores[arm][fi].mean(axis=1) - scores[arm][mi].mean(axis=1)
    for key in ("auc", "D"):
        draws["delta_" + key] = draws["adapted_" + key] - draws["source_only_" + key]
    return draws


def run(work, output):
    start = time.perf_counter()
    config_path = AUDIT / "config.json"
    config = json.loads(config_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    files = ("reproduction_checks.json", "predictions.csv", "bootstrap_scores.csv", "metrics.json", "scores.png")
    if any((output / name).exists() for name in (*files, "run_log.json")):
        raise FileExistsError("Use a fresh output directory to preserve previous results")
    log = {
        "started_utc": utc_now(), "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "versions": {"python": platform.python_version(),
                     **{k: version(k) for k in ("numpy", "scipy", "scikit-learn", "matplotlib")}},
        "platform": platform.platform(), "config_sha256": sha256(config_path),
        "code_sha256": {name: sha256(ROOT / "scripts" / name) for name in (
            Path(__file__).name, "plot_c2_transfer_scores.py", "run_lemon_diagnostic.py",
            "audit_lemon_diagnostic.py", "run_resting_eeg_c2.py")},
        "model": "No stored model or external predictions found. Refit C2 once on HBN, no refitting in bootstrap.",
    }
    for key, base in (("cache_sha256", work), ("repository_sha256", ROOT)):
        log[key] = {name: sha256(base / name) for name in config[key]}
        if log[key] != config[key]:
            raise ValueError(f"{key} mismatch: {[k for k in config[key] if config[key][k] != log[key][k]]}")

    y, probabilities, scores, means, points = reproduce(work, output, config)
    settings = config["bootstrap"]
    log["bootstrap_started_utc"] = utc_now()
    draws = bootstrap(y, probabilities, scores, settings)
    columns = [arm + "_" + key for key in ("auc", "D") for arm in (*ARMS, "delta")]
    with (output / "bootstrap_scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw", *columns])
        for i, row in enumerate(zip(*(draws[k] for k in columns), strict=True), 1):
            writer.writerow([i, *row])
    results = {
        k: {"estimate": points[k], "CI95": np.quantile(draws[k], settings["quantiles"],
                                                       method=settings["method"]).tolist()}
        for k in columns
    }
    low, high = results[config["primary"]]["CI95"]
    null = config["auc_null"]
    direction = "позитивне" if low > null else "протилежне" if high < null else "невизначено"
    write_json(output / "metrics.json", {
        "status": config["status"], "independent_people": config["roles"], "test_class_counts": class_counts(y),
        "positive_class": "F", "primary": config["primary"], "ranking": direction,
        "definitions": {"auc": "P(score_F > score_M) + 0.5 P(tie), based on predicted P(F)",
                        "score": "s = w^T z + b, z standardized using HBN",
                        "D": config["D"], "delta": config["delta"],
                        "CI95": "Conditional percentile intervals for test people, fixed model and calibration."},
        "bootstrap": settings, "results": results, "mean_scores_and_projection_check": means,
    })
    plot(output / "predictions.csv", output / "scores.png")
    log["outputs_sha256"] = {name: sha256(output / name) for name in files}
    log["finished_utc"] = utc_now()
    log["total_elapsed_seconds"] = time.perf_counter() - start
    write_json(output / "run_log.json", log)
    print(config["primary"], results[config["primary"]], direction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=AUDIT)
    args = parser.parse_args()
    run(args.work, args.output)
