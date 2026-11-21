"""Audit Human CSV-only negatives on fixed cold-target test rows and scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_input_variants import FOLDS, load_input, pool_summary


SOURCES = ("L2_historical", "L2_strict", "lr", "gbt", "esm_mlp", "DrugBAN", "MolTrans")
BUNDLE = Path(__file__).resolve().parents[1]


def hash_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def load_pool(root, paths):
    rows = [row for path in paths for row in load_input(root, path)[0]]
    return pool_summary(rows)[0]


def auc(labels, scores):
    positive = scores[labels == 1]
    negative = np.sort(scores[labels == 0])
    if not len(positive) or not len(negative):
        return None
    wins = np.searchsorted(negative, positive, side="left").sum()
    wins_and_ties = np.searchsorted(negative, positive, side="right").sum()
    return float((wins + wins_and_ties) / (2 * len(positive) * len(negative)))


def measure(labels, scores, pairs, row_ids, keep):
    groups = defaultdict(list)
    for index in np.flatnonzero(keep):
        groups[pairs[index][0]].append(index)
    eligible = [indices for indices in groups.values() if len(set(labels[indices])) == 2]
    eligible_rows = [index for indices in eligible for index in indices]
    weights = [int(labels[g].sum()) * int((labels[g] == 0).sum()) for g in eligible]
    endpoints = {}
    for name, values in scores.items():
        within = [auc(labels[g], values[g]) for g in eligible]
        endpoints[name] = {
            "pooled": auc(labels[keep], values[keep]),
            "eligible_pooled": auc(labels[eligible_rows], values[eligible_rows]),
            "within_macro": float(np.mean(within)) if eligible else None,
            "within_pair_weighted": float(np.average(within, weights=weights)) if eligible else None,
        }
    test_rows = int(keep.sum())
    return {
        "test_rows": test_rows,
        "test_drugs": len(groups),
        "eligible_rows": len(eligible_rows),
        "eligible_row_fraction": len(eligible_rows) / test_rows,
        "eligible_drugs": len(eligible),
        "eligible_drug_fraction": len(eligible) / len(groups),
        "within_drug_comparisons": sum(weights),
        "eligible_pair_ids": sorted(str(row_ids[index]) for index in eligible_rows),
        "endpoints": endpoints,
    }


def audit(root, evidence):
    raw_dir = Path("data_raw")
    raw = load_pool(root, [raw_dir / f"Human_{fold}.txt" for fold in FOLDS])
    csv_pool = load_pool(root, [Path(f"datasets/human/random/{fold}.csv") for fold in FOLDS])
    if not raw.keys() <= csv_pool.keys() or any(raw[pair] != csv_pool[pair] for pair in raw):
        raise ValueError("The Human TXT pool is not a label-concordant subset of the CSV pool")
    csv_only = csv_pool.keys() - raw.keys()
    if any(csv_pool[pair] != 0 for pair in csv_only):
        raise ValueError("A CSV-only Human pair has a positive label")

    pairs_by_id = {hash_text(f"{drug}\t{target}"): (drug, target) for drug, target in csv_pool}
    manifest = json.loads((evidence / "score_pack_manifest.json").read_text(encoding="utf-8"))["files"]
    split_results = []
    for seed in range(5):
        name = f"human_cold_target_s{seed}.npz"
        path = evidence / "scores" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]["packed_sha256"]:
            raise ValueError(f"Score pack checksum mismatch: {name}")
        with np.load(path, allow_pickle=False) as pack, np.load(evidence / "refits/scores" / name, allow_pickle=False) as refit:
            for field in ("row_id", "label", "drug", "target"):
                np.testing.assert_array_equal(pack[field], refit[field])
            np.testing.assert_array_equal(pack["L2"], refit["L2_historical"].astype(pack["L2"].dtype))
            labels, row_ids = pack["label"], pack["row_id"]
            pairs = [pairs_by_id[row_id] for row_id in row_ids]
            np.testing.assert_array_equal(labels, [csv_pool[pair] for pair in pairs])
            scores = {name: pack[name] for name in SOURCES[2:]}
            scores.update(L2_historical=pack["L2"], L2_strict=refit["L2_strict"])
            keep = np.array([pair not in csv_only for pair in pairs])
            baseline = measure(labels, scores, pairs, row_ids, np.ones(len(labels), dtype=bool))
            excluded = measure(labels, scores, pairs, row_ids, keep)
            removed_ids = sorted(str(row_id) for row_id in row_ids[~keep])
            split_results.append({
                "seed": seed,
                "csv_only_negative_test_rows": len(removed_ids),
                "removed_pair_ids": removed_ids,
                "csv_only_negative_eligible_rows": len(set(removed_ids).intersection(baseline["eligible_pair_ids"])),
                "original": baseline,
                "after_test_row_exclusion": excluded,
            })

    matched = [split for split in split_results if split["original"]["eligible_drugs"]]
    return {
        "scope": "Fixed test partitions and saved scores. No split regeneration or model refitting.",
        "csv_only_negative_pairs": len(csv_only),
        "matched_seeds": [split["seed"] for split in matched],
        "matched_full_pooled_means": {
            stage: {
                name: float(np.mean([split[stage]["endpoints"][name]["pooled"] for split in matched]))
                for name in SOURCES
            }
            for stage in ("original", "after_test_row_exclusion")
        },
        "splits": split_results,
    }


def omit_row_ids(report):
    for split in report["splits"]:
        del split["removed_pair_ids"]
        for stage in ("original", "after_test_row_exclusion"):
            del split[stage]["eligible_pair_ids"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BUNDLE.parent)
    parser.add_argument("--output", type=Path, help="Write the deterministic JSON report to this file.")
    args = parser.parse_args()
    evidence = BUNDLE / "evidence"
    result = omit_row_ids(audit(args.root.resolve(), evidence))
    expected = json.loads((evidence / "human_fixed_test_sensitivity.json").read_text(encoding="utf-8"))
    assert result == expected, "Human sensitivity replay differs from the archived report"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: fixed-test Human sensitivity audit, including all five splits and 43 flagged negatives.")


if __name__ == "__main__":
    main()
