"""Evaluate the frozen HBN → LEMON covariance-transfer pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/research/resting_eeg_c2_v1.json"
CONFIG = json.loads(CONFIG_PATH.read_text())
SEED = CONFIG["seed"]
CALIBRATION = CONFIG["target_calibration_people"]
AGE_GROUPS = {
    **dict.fromkeys(("20-25", "25-30", "30-35", "35-40"), "young"),
    **dict.fromkeys(("55-60", "60-65", "65-70", "70-75", "75-80"), "old"),
}


def load_cohort(path):
    with np.load(path, allow_pickle=False) as arrays:
        ids = arrays["ids"].astype(str)
        hashes = arrays["signal_hashes"].astype(str)
        covs = np.asarray(arrays["covs"], dtype=np.float64)
    if ids.ndim != 1 or hashes.shape != ids.shape or covs.shape != (len(ids), 7, 7):
        raise ValueError(f"{path.parent.name}: inconsistent participant and covariance dimensions")
    if any(not item.strip() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path.parent.name}: empty or duplicate participant ID")
    if any(not item.strip() for item in hashes) or len(set(hashes)) != len(hashes):
        raise ValueError(f"{path.parent.name}: empty or duplicate decoded-signal fingerprint")
    if (not np.isfinite(covs).all() or not np.allclose(covs, covs.swapaxes(-1, -2))
            or np.any(np.linalg.eigvalsh(covs) <= 0)):
        raise ValueError(f"{path.parent.name}: invalid positive-definite covariance")
    return ids, hashes, covs


def label_subset(path, ids, *, target):
    wanted = set(ids)
    seen = set()
    labels = {}
    ages = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            person = row["id"]
            if person in seen:
                raise ValueError(f"{path.parent.name}: duplicate metadata key")
            seen.add(person)
            if person not in wanted:
                continue
            sex = row["sex"]
            if sex not in ("M", "F"):
                raise ValueError(f"{path.parent.name}: selected sex field outside M/F")
            labels[person] = int(sex == "F")
            if target:
                age = row["age"].strip().replace("–", "-").replace("−", "-")
                if age not in AGE_GROUPS:
                    raise ValueError("LEMON: unknown age bin in evaluated labels")
                ages[person] = AGE_GROUPS[age]
    if set(labels) != wanted:
        raise ValueError(f"{path.parent.name}: selected signal IDs lack metadata")
    return np.array([labels[i] for i in ids]), np.array([ages[i] for i in ids]) if target else None


def target_split(ids):
    ordered = sorted(
        range(len(ids)),
        key=lambda i: hashlib.sha256(f"C2-v1|{ids[i]}".encode()).digest(),
    )
    return np.array(ordered[:CALIBRATION], dtype=int), np.array(ordered[CALIBRATION:], dtype=int)


def tangent(covs, reference):
    eigenvalues, vectors = np.linalg.eigh(reference)
    whitening = (vectors * eigenvalues**-0.5) @ vectors.T
    centered = whitening @ covs @ whitening
    eigenvalues, vectors = np.linalg.eigh(centered)
    if np.any(eigenvalues <= 0):
        raise ValueError("nonpositive eigenvalue after congruence")
    logs = (vectors * np.log(eigenvalues)[:, None, :]) @ vectors.swapaxes(-1, -2)
    row, col = np.triu_indices(reference.shape[0])
    return logs[:, row, col] * np.where(row == col, 1, np.sqrt(2))


def fit_source(covs, y):
    reference = covs.mean(axis=0)
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=CONFIG["logistic_C"], class_weight="balanced", solver="lbfgs", max_iter=CONFIG["logistic_max_iter"],
    ))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(tangent(covs, reference), y)
    return reference, model


def describe_arm(y, probabilities):
    labels = probabilities >= 0.5
    matrix = confusion_matrix(y, labels, labels=[0, 1])
    ba = float(balanced_accuracy_score(y, labels))
    if not np.isclose(ba, (matrix.diagonal() / matrix.sum(axis=1)).mean(), rtol=0, atol=1e-14):
        raise ValueError("balanced accuracy disagrees with recalls from the confusion matrix")
    return {
        "balanced_accuracy": ba,
        "auc": float(roc_auc_score(y, probabilities)),
        "confusion_true_by_predicted_M_F": matrix.tolist(),
    }


def paired_intervals(y, baseline, adapted):
    rng = np.random.default_rng(SEED)
    estimates = np.zeros((CONFIG["bootstrap_draws"], 2))
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        draws = rng.choice(indices, size=(len(estimates), len(indices)))
        estimates[:, 0] += 0.5 * (baseline[draws] == label).mean(axis=1)
        estimates[:, 1] += 0.5 * (adapted[draws] == label).mean(axis=1)
    delta = estimates[:, 1] - estimates[:, 0]
    # Equal rational differences can differ from zero by IEEE-754 roundoff.
    delta[np.abs(delta) < 1e-14] = 0.0
    return [np.quantile(x, [0.025, 0.975]).tolist() for x in (*estimates.T, delta)]


def negative_control(y, ages, adapted, observed):
    rng = np.random.default_rng(CONFIG["permutation_seed"])
    permutations = CONFIG["permutations"]
    n_m, n_f = np.bincount(y, minlength=2)
    null = np.zeros(permutations)
    age_counts = {}
    # Preserves age-bin-group label totals and the predictions for every individual.
    for group in ("young", "old"):
        mask = ages == group
        group_y = y[mask]
        age_counts[group] = class_counts(group_y)
        shuffled = rng.permuted(np.broadcast_to(group_y, (permutations, len(group_y))), axis=1)
        pred = adapted[mask]
        true_m = ((shuffled == 0) & (pred == 0)).sum(axis=1)
        true_f = ((shuffled == 1) & (pred == 1)).sum(axis=1)
        null += 0.5 * (true_m / n_m + true_f / n_f)
    return {
        "fixed_prediction_age_stratified_label_permutations": permutations,
        "seed": CONFIG["permutation_seed"],
        "test_counts_by_age_group": age_counts,
        "null_mean_BA": float(null.mean()),
        "null_central_95pct_BA": np.quantile(null, [0.025, 0.975]).tolist(),
        "one_sided_p": float((1 + np.count_nonzero(null >= observed - 1e-12)) / (permutations + 1)),
    }


def class_counts(y):
    counts = np.bincount(y, minlength=2)
    return {"M": int(counts[0]), "F": int(counts[1])}


def evaluate(work, out):
    source_ids, source_hashes, source = load_cohort(work / "hbn/cohort.npz")
    target_ids, target_hashes, target = load_cohort(work / "lemon/cohort.npz")
    if set(source_ids) & set(target_ids) or set(source_hashes) & set(target_hashes):
        raise ValueError("exact participant ID or decoded-signal fingerprint overlaps domains")
    cal, test = target_split(target_ids)
    if set(cal) & set(test) or sorted([*cal, *test]) != list(range(len(target_ids))):
        raise ValueError("calibration and test fail participant partition check")
    out["independent_people"] = {
        "HBN_source": len(source), "LEMON_calibration": len(cal), "LEMON_test": len(test),
    }
    out["role_id_sha256"] = {
        role: hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
        for role, ids in (("HBN_source", source_ids), ("LEMON_calibration", target_ids[cal]),
                          ("LEMON_test", target_ids[test]))
    }
    out["integrity"] = "Valid shapes, finite SPD matrices, unique IDs and signal hashes, disjoint participant roles."
    if len(cal) != CALIBRATION or len(test) < 2:
        raise ValueError("insufficient LEMON people for calibration and evaluable test")
    y_source, _ = label_subset(work / "hbn/labels.csv", source_ids, target=False)
    out["source_class_counts"] = class_counts(y_source)
    if min(out["source_class_counts"].values()) < CONFIG["source_folds"]:
        raise ValueError("fewer than five source people in at least one class")
    source_oof = np.empty(len(source))
    folds = StratifiedKFold(n_splits=CONFIG["source_folds"], shuffle=True, random_state=SEED)
    for train, valid in folds.split(source, y_source):
        reference, model = fit_source(source[train], y_source[train])
        source_oof[valid] = model.predict_proba(tangent(source[valid], reference))[:, 1]
    out["within_source_oof"] = describe_arm(y_source, source_oof)

    reference, model = fit_source(source, y_source)
    prob0 = model.predict_proba(tangent(target[test], reference))[:, 1]
    prob1 = model.predict_proba(tangent(target[test], target[cal].mean(axis=0)))[:, 1]
    # The first access to target labels is after both prediction vectors are frozen.
    y, ages = label_subset(work / "lemon/labels.csv", target_ids[test], target=True)
    counts = class_counts(y)
    out["test_class_counts"] = counts
    if min(counts.values()) == 0:
        raise ValueError("target test contains only one class")
    no_adapt, adapt = describe_arm(y, prob0), describe_arm(y, prob1)
    pred0, pred1 = prob0 >= 0.5, prob1 >= 0.5
    ci0, ci1, ci_delta = paired_intervals(y, pred0, pred1)
    no_adapt["BA_CI95"], adapt["BA_CI95"] = ci0, ci1
    out["source_only"], out["adapted"] = no_adapt, adapt
    delta = adapt["balanced_accuracy"] - no_adapt["balanced_accuracy"]
    out["primary"] = {"estimate": delta, "CI95": ci_delta}
    out["paired_discordance"] = {
        label: {
            "only_adapted_correct": int(np.count_nonzero((y == k) & (pred1 == y) & (pred0 != y))),
            "only_source_only_correct": int(np.count_nonzero((y == k) & (pred0 == y) & (pred1 != y))),
        } for k, label in enumerate(("M", "F"))
    }
    control = negative_control(y, ages, pred1, adapt["balanced_accuracy"])
    out["negative_control"] = control
    halfwidth = 0.49 * math.sqrt(1 / counts["M"] + 1 / counts["F"])
    out["worst_case_test_BA_halfwidth"] = halfwidth
    if halfwidth > CONFIG["max_test_BA_halfwidth"]:
        out["decision_reason"] = "Test class counts do not meet the prespecified precision criterion."
    elif np.isclose(ci_delta[0], ci_delta[1], rtol=0, atol=1e-12):
        out["decision_reason"] = "Degenerate paired difference interval."
    elif ci_delta[0] > 0 and ci1[0] > 0.5 and control["one_sided_p"] <= CONFIG["max_control_p"]:
        out["decision"] = "продовжити"
        out["decision_reason"] = "Positive paired difference and above-chance adapted BA pass the age-stratified control."
    elif ci_delta[1] < 0:
        out["decision"] = "відкласти"
        out["decision_reason"] = "The upper bound on the paired difference is below zero."
    else:
        out["decision_reason"] = "Directional decision criteria were not met."


def run(work):
    out = {
        "candidate": "C2", "protocol": "v1", "decision": "невизначено",
        "definitions": {
            "unit": "one person, one prediction per arm, F positive at probability >=0.5",
            "primary": "LEMON test BA(adapted) minus BA(source-only), proportion units",
            "balanced_accuracy": "(recall_M + recall_F)/2; chance = 0.5",
            "auc": "ROC area using the unthresholded F probabilities, descriptive",
            "uncertainty": "Paired test-person bootstrap within M/F, 10000 draws with replacement, percentile 95% CI, seed 20261201. Conditional on the fixed source fit and calibration cohort.",
            "negative_control": "Permute LEMON test labels within published young/old age groups, keeping both group prevalence and adapted predictions fixed. Upper-tail Monte Carlo p includes ties and the plus-one correction.",
            "worst_case_test_BA_halfwidth": "0.49 * sqrt(1/nM + 1/nF); required <=0.10",
        },
        "source_only": None, "adapted": None, "primary": {"estimate": None, "CI95": None},
    }
    try:
        evaluate(work, out)
    except (ValueError, KeyError, OSError, ConvergenceWarning, np.linalg.LinAlgError) as error:
        out["decision_reason"] = str(error)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.work)
    protocol = ROOT / "docs/research/resting_eeg/pilot/protocol_v1.md"
    result["protocol_sha256"] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    result["config_sha256"] = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(result["decision"], result["decision_reason"])


if __name__ == "__main__":
    main()
