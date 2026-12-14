"""Replay the headline BindingDB cold-target results from frozen scores."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from review_score_diagnostics import MODELS, PAPER, archive_scores, auroc


def replay_split(source, seed):
    name = f"bindingdb_cold_target_s{seed}"
    scores = archive_scores(source, name)
    refit = archive_scores(source, name, refit=True)
    for field in ("row_id", "label", "drug", "target"):
        np.testing.assert_array_equal(scores[field], refit[field])

    labels = scores["label"]
    drugs = scores["drug"]
    order = np.argsort(drugs, kind="stable")
    boundaries = np.flatnonzero(drugs[order][1:] != drugs[order][:-1]) + 1
    groups = np.split(order, boundaries)
    positives = np.array([labels[group].sum() for group in groups])
    negatives = np.array([len(group) for group in groups]) - positives
    eligible = (positives > 0) & (negatives > 0)
    eligible_groups = [group for group, keep in zip(groups, eligible) if keep]
    eligible_rows = np.concatenate(eligible_groups)
    weights = positives[eligible] * negatives[eligible]

    vectors = [refit["L2_strict"], *(scores[model] for model in MODELS)]
    full = np.array([auroc(labels, vector) for vector in vectors])
    restricted = np.array([auroc(labels[eligible_rows], vector[eligible_rows]) for vector in vectors])
    reversals = np.sum((full[1:] < full[0]) & (restricted[1:] > restricted[0]))

    lr = scores["lr"]
    drugban = scores["DrugBAN"]
    within_drug_margins = [auroc(labels[group], lr[group]) - auroc(labels[group], drugban[group])
                           for group in eligible_groups]
    eligible_margin = restricted[1 + MODELS.index("lr")] - restricted[1 + MODELS.index("DrugBAN")]
    within_margin = np.average(within_drug_margins, weights=weights)
    return (full[0], restricted[0]), reversals, (eligible_margin, within_margin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PAPER / "evidence",
                        help="Evidence directory or frozen replay ZIP")
    args = parser.parse_args()
    source = nullcontext(args.archive) if args.archive.is_dir() else ZipFile(args.archive)
    with source as archive:
        results = [replay_split(archive, seed) for seed in range(5)]

    reference_values, reversal_counts, lr_drugban_margins = zip(*results)
    full, restricted = np.mean(reference_values, axis=0)
    reversals = sum(reversal_counts)
    eligible_margin, within_margin = np.mean(lr_drugban_margins, axis=0)
    np.testing.assert_array_equal(np.round([full, restricted], 4), [0.8003, 0.5350])
    np.testing.assert_equal(reversals, 24)
    np.testing.assert_array_equal(np.round([eligible_margin, within_margin], 4), [-0.0241, 0.0255])

    print(f"Strict L2 pooled AUROC (full -> eligible): {full:.4f} -> {restricted:.4f}")
    print(f"Negative-to-positive margins against strict L2: {reversals}/{len(results) * len(MODELS)}")
    print(f"LR minus DrugBAN (eligible pooled -> pair-weighted within-drug): "
          f"{eligible_margin:+.4f} -> {within_margin:+.4f}")


if __name__ == "__main__":
    main()
