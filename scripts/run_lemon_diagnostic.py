"""Fit the prespecified within-LEMON OOF diagnostic and its age-conditional null."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from run_resting_eeg_c2 import CONFIG as C2_CONFIG
from run_resting_eeg_c2 import describe_arm, fit_source, tangent


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def pooled_oof(covs, y, config):
    splitter = StratifiedKFold(n_splits=config["n_splits"], shuffle=config["shuffle"],
                               random_state=config["split_seed"])
    folds = np.zeros(len(y), dtype=int)
    probabilities = np.empty(len(y))
    for k, (train, valid) in enumerate(splitter.split(covs, y), 1):
        if np.intersect1d(train, valid).size or folds[valid].any():
            raise ValueError("participant overlap in OOF split")
        # fit_source sees only this fold's training covariances and labels.
        center, model = fit_source(covs[train], y[train])
        if model[0].n_samples_seen_ != len(train) or model.classes_.tolist() != [0, 1]:
            raise ValueError("scaler fit size or model class order disagrees with protocol")
        probabilities[valid] = model.predict_proba(tangent(covs[valid], center))[:, 1]
        folds[valid] = k
    if not folds.all() or not np.isfinite(probabilities).all():
        raise ValueError("missing or nonfinite OOF prediction")
    return folds, probabilities


def ba_numerator(labels, probabilities, threshold):
    # BA = (correct_M*n_F + correct_F*n_M) / (2*n_F*n_M). Permutations
    # preserve the denominator, allowing exact tail comparisons including ties.
    predictions = probabilities >= threshold
    n_m, n_f = np.bincount(labels, minlength=2)
    correct_m = np.count_nonzero((labels == 0) & ~predictions)
    correct_f = np.count_nonzero((labels == 1) & predictions)
    return int(correct_m * n_f + correct_f * n_m)


def verify_config(config, work):
    expected = {"n_splits": 5, "shuffle": True, "split_seed": 20261201,
                "permutations": 999, "permutation_seed": 20261202,
                "ba_threshold": 0.5, "max_p": 0.05, "probability_threshold": 0.5}
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError("diagnostic settings differ from the prespecified protocol")
    if C2_CONFIG["logistic_C"] != 1 or C2_CONFIG["logistic_max_iter"] != 1000:
        raise ValueError("original C2 LR parameters have changed")
    for key, directory in (("input_sha256", work), ("repository_sha256", ROOT)):
        if not config[key]:
            raise ValueError(f"{key} is empty")
        for relative_path, expected_sha in config[key].items():
            if sha256(directory / relative_path) != expected_sha:
                raise ValueError(f"{key} mismatch: {relative_path}")


def run(work, config_path, output):
    from audit_lemon_diagnostic import prepare

    start = time.perf_counter()
    config = json.loads(config_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    generated = ("metrics.json", "run_log.json", "oof_predictions.csv",
                 "participant_manifest.csv", "permutation_scores.csv")
    if any((output / name).exists() for name in generated):
        raise FileExistsError("Diagnostic outputs already exist. Choose a fresh output directory.")
    log_path = output / "run_log.json"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    log = {
        "status": "in_progress", "started_utc": utc_now(), "git_revision": revision,
        "versions": {"python": platform.python_version(),
                     **{pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn")}},
        "platform": platform.platform(),
        "sha256": {p.name: sha256(p) for p in (config_path, config_path.with_name("protocol.md"),
                   Path(__file__), Path(__file__).with_name("audit_lemon_diagnostic.py"))},
    }
    write_json(log_path, log)
    verify_config(config, work)
    ids, covs, y, ages, roles = (np.asarray(a) for a in prepare(work))
    order = np.argsort(ids, kind="stable")
    ids, covs, y, ages, roles = (a[order] for a in (ids, covs, y, ages, roles))
    if len(set(ids)) != len(ids) or set(y) != {0, 1} or min(np.bincount(y)) < config["n_splits"]:
        raise ValueError("participant IDs or class counts do not support the fixed CV")
    categories = sorted(set(ages), key=lambda label: int(label.split("-")[0]))
    if categories != config["age_categories"]:
        raise ValueError("age categories differ from the frozen config")
    strata = [np.flatnonzero(ages == cat) for cat in categories]
    n_m, n_f = (int(n) for n in np.bincount(y))
    denominator = 2 * n_m * n_f
    threshold = config["probability_threshold"]
    folds, probabilities = pooled_oof(covs, y, config)
    observed = describe_arm(y, probabilities)
    observed_num = ba_numerator(y, probabilities, threshold)
    matrix = np.asarray(observed["confusion_true_by_predicted_M_F"])
    if (matrix.sum(axis=1).tolist() != [n_m, n_f]
            or not np.isclose(observed["balanced_accuracy"], observed_num / denominator)):
        raise ValueError("pooled metric, counts and independent BA check disagree")
    log["observed_finished_utc"] = utc_now()
    write_json(log_path, log)

    with ((output / "participant_manifest.csv").open("w", newline="") as manifest_stream,
          (output / "oof_predictions.csv").open("w", newline="") as oof_stream):
        manifest = csv.writer(manifest_stream, lineterminator="\n")
        oof = csv.writer(oof_stream, lineterminator="\n")
        manifest.writerow(["participant_id", "original_c2_role", "true_label", "age_category", "observed_fold"])
        oof.writerow(["participant_id", "fold", "true_label", "probability_F", "predicted_label"])
        for i, subject in enumerate(ids):
            label = "F" if y[i] else "M"
            manifest.writerow([subject, roles[i], label, ages[i], folds[i]])
            oof.writerow([subject, folds[i], label, probabilities[i], "F" if probabilities[i] >= threshold else "M"])

    rng = np.random.default_rng(config["permutation_seed"])
    budget = config["permutations"]
    null_numerators = np.empty(budget, dtype=int)
    perm_start = time.perf_counter()
    log["permutations_started_utc"] = utc_now()
    with (output / "permutation_scores.csv").open("w", newline="") as stream:
        scores = csv.writer(stream, lineterminator="\n")
        scores.writerow(["permutation", "balanced_accuracy", "ba_numerator", "ba_denominator"])
        for i in range(budget):
            y_perm = y.copy()
            for idx in strata:
                y_perm[idx] = rng.permutation(y[idx])
                if y_perm[idx].sum() != y[idx].sum():
                    raise ValueError("within-age class counts changed")
            _, perm_prob = pooled_oof(covs, y_perm, config)
            numerator = ba_numerator(y_perm, perm_prob, threshold)
            null_numerators[i] = numerator
            scores.writerow([i + 1, numerator / denominator, numerator, denominator])
            if i == 0:
                duration = time.perf_counter() - perm_start
                log.update(first_permutation_finished_utc=utc_now(), first_permutation_seconds=duration,
                           estimated_999_permutation_seconds=duration * budget)
                write_json(log_path, log)

    null = null_numerators / denominator
    tail = int(np.count_nonzero(null_numerators >= observed_num))
    p = (1 + tail) / (1 + budget)
    ba = observed["balanced_accuracy"]
    quantiles = np.quantile(null, [0.025, 0.5, 0.975], method="linear")
    output_metrics = {
        "analysis": "exploratory_within_LEMON", "independent_people": len(ids),
        "class_counts": {"M": n_m, "F": n_f},
        "pooled_oof": {**observed, "recall_M": matrix[0, 0] / n_m,
                       "recall_F": matrix[1, 1] / n_f, "ba_numerator": observed_num,
                       "ba_denominator": denominator, "positive_class": "F"},
        "permutation_null": {"permutations": budget, "mean_BA": float(null.mean()),
                            "quantiles_linear": dict(zip(("0.025", "0.5", "0.975"), quantiles)),
                            "tail_greater_or_equal": tail, "one_sided_p_plus_one": p},
        "observed_minus_null_mean_BA": ba - float(null.mean()),
        "supports_within_LEMON_predictability": ba > config["ba_threshold"] and p <= config["max_p"],
        "checks": {"unique_participant_ids": len(set(ids)), "oof_predictions_per_person": 1,
                   "observed_validation_sizes": np.bincount(folds)[1:].tolist(),
                   "train_validation_overlap": 0, "observed_confusion_total": int(matrix.sum()),
                   "fold_local_fits": (budget + 1) * config["n_splits"],
                   "within_age_label_counts_preserved_each_permutation": True},
    }
    write_json(output / "metrics.json", output_metrics)
    log.update(status="complete", completed_permutations=budget,
               permutations_elapsed_seconds=time.perf_counter() - perm_start, finished_utc=utc_now(),
               total_elapsed_seconds=time.perf_counter() - start)
    write_json(log_path, log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.work, args.config, args.output_dir)
