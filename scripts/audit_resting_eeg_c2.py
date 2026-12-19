"""Reconcile C2 acquisition ledgers and write the public, aggregate-only data audit."""

import argparse
import csv
import json
from collections import Counter

from run_resting_eeg_c2 import CALIBRATION, load_cohort, target_split


def build_audit(work):
    rows = []

    def add(dataset, kind, stage, people, recordings=None, detail=""):
        # One resting acquisition per represented person in both released EEG inventories.
        rows.append((dataset, kind, stage, people, recordings, recordings,
                     0 if recordings is not None else None, detail))

    cohorts = {}
    all_signals = set()
    all_ids = set()
    for domain in ("hbn", "lemon"):
        directory = work / domain
        summary = json.loads((directory / "audit.json").read_text())
        with (directory / "ledger.csv").open(newline="") as stream:
            ledger = list(csv.DictReader(stream))
        ids, hashes, _ = load_cohort(directory / "cohort.npz")
        observed_ids = {row["id"] for row in ledger}
        if len(ledger) != len(observed_ids) or all_ids & observed_ids:
            raise ValueError("Duplicate or overlapping roster identifiers")
        all_ids.update(observed_ids)
        kept = [row for row in ledger if row["status"] == "included"]
        hash_field = "signal_sha256" if domain == "hbn" else "signal_hash"
        decoded = [row for row in ledger if row[hash_field]]
        if dict(zip(ids, hashes, strict=True)) != {row["id"]: row[hash_field] for row in kept}:
            raise ValueError("Acquisition ledger differs from analysis input")
        fingerprints = {row[hash_field] for row in decoded}
        if len(fingerprints) != len(decoded) or all_signals & fingerprints:
            raise ValueError("Duplicate decoded signal fingerprint")
        all_signals.update(fingerprints)
        cohorts[domain] = ids
        name = domain.upper()
        if domain == "hbn":
            roster = summary["roster"]
            n_rest = summary["inventory_set_paths"]
            if summary["attempted"] != n_rest or summary["decoded"] != len(decoded):
                raise ValueError("Incomplete HBN acquisition ledger")
            add(name, "inventory", "participants.tsv", roster)
            add(name, "inventory", "resting_task_files", n_rest, n_rest,
                "RestingState availability flags matched to snapshot .set paths")
            accepted = {"included", "excluded"}
            reasons = Counter(row["reason"] for row in ledger if row["status"] == "excluded")
            verified = sum(bool(row["rest_start_s"]) for row in ledger)
        else:
            roster = summary["bids_people"]
            n_rest = summary["bids_recordings"]
            if summary["verified_signal_reads"] != len(decoded):
                raise ValueError("Incomplete LEMON acquisition ledger")
            add(name, "inventory", "MPI_demographic_table", summary["demographic_people"])
            add(name, "inventory", "BIDS_EEG_people_linked_to_MPI", roster, n_rest,
                "BIDS sex missing for every row; exact-key join to MPI CSV")
            add(name, "exclusion", "MPI_ID_without_BIDS_EEG", summary["demographic_people_without_bids"], 0)
            accepted = {"included", "missing_rest_events", "unverified_rest_interval", "missing_channel",
                        "bad_channel", "fewer_than_two_clean_epochs", "nonfinite_signal",
                        "unexpected_sampling_or_shape", "zero_or_invalid_spatial_variance"}
            reasons = Counter(row["status"] for row in ledger if row["status"] != "included")
            verified = len(decoded)
        if len(ledger) != roster or any(row["status"] not in accepted for row in ledger):
            raise ValueError("Acquisition incomplete or technical failure pending")
        add(name, "checkpoint", "rest_window_verified", verified, verified)
        add(name, "checkpoint", "signal_decoded", len(decoded), len(decoded))
        for reason, count in sorted(reasons.items()):
            add(name, "exclusion", reason, count,
                0 if reason == "manifest_resting_state_unavailable" else count)
        add(name, "checkpoint", "passed_QC", len(kept), len(kept))
        for epoch_count, count in sorted(Counter(row["n_good"] for row in kept).items()):
            add(name, "QC_breakdown", f"accepted_{epoch_count}_of_3_epochs", count, count)
    if len(cohorts["lemon"]) <= CALIBRATION:
        raise ValueError("Insufficient independent LEMON participants for both roles")
    cal, test = target_split(cohorts["lemon"])
    add("HBN", "role", "labelled_source", len(cohorts["hbn"]), len(cohorts["hbn"]))
    add("LEMON", "role", "unlabelled_calibration", len(cal), len(cal))
    add("LEMON", "role", "held_out_people", len(test), len(test),
        "Two predictions per test recording; longitudinal recording pairs = 0")
    return rows


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = build_audit(args.work)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("dataset", "kind", "stage_or_reason", "people", "represented_sessions",
                         "rest_recordings", "longitudinal_recording_pairs", "detail"))
        writer.writerows(rows)
