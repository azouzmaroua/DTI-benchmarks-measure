"""Decompose strict L2's full pooled AUROC on the five BindingDB cold-target splits."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from review_score_diagnostics import PAPER, archive_scores, auroc


CLASSES = ("same_drug", "both_eligible", "one_eligible", "neither_eligible")


def tally(positives, negatives):
    """Count all positive–negative comparisons, wins, and exact score ties."""
    negatives = np.sort(negatives)
    wins = np.searchsorted(negatives, positives, side="left")
    wins_or_ties = np.searchsorted(negatives, positives, side="right")
    return (
        len(positives) * len(negatives),
        int(wins.sum()),
        int((wins_or_ties - wins).sum()),
    )


def split_partition(archive, seed):
    name = f"bindingdb_cold_target_s{seed}"
    pack = archive_scores(archive, name)
    refit = archive_scores(archive, name, refit=True)
    for field in ("row_id", "label", "drug", "target"):
        np.testing.assert_array_equal(pack[field], refit[field])
    labels = pack["label"]
    scores = refit["L2_strict"]
    np.testing.assert_array_equal(np.unique(labels), [0, 1])
    assert scores.shape == labels.shape and np.isfinite(scores).all()

    _, groups = np.unique(pack["drug"], return_inverse=True)
    group_sizes = np.bincount(groups)
    positive = labels == 1
    pos = np.bincount(groups[positive], minlength=len(group_sizes))
    neg = group_sizes - pos
    both_labels = (pos >= 1) & (neg >= 1)
    higher_support = (pos >= 2) & (neg >= 2)
    eligible_rows = both_labels[groups]
    assert np.all(eligible_rows[higher_support[groups]])
    score_min = np.full(len(group_sizes), np.inf)
    score_max = np.full(len(group_sizes), -np.inf)
    np.minimum.at(score_min, groups, scores)
    np.maximum.at(score_max, groups, scores)
    np.testing.assert_array_equal(score_min, score_max)

    p_eligible, n_eligible = scores[positive & eligible_rows], scores[~positive & eligible_rows]
    p_other, n_other = scores[positive & ~eligible_rows], scores[~positive & ~eligible_rows]
    same = int((pos * neg).sum())
    eligible_pairs, eligible_wins, eligible_ties = tally(p_eligible, n_eligible)
    one = tuple(sum(parts) for parts in zip(tally(p_eligible, n_other), tally(p_other, n_eligible)))
    counts = {
        "same_drug": (same, 0, same),
        "both_eligible": (eligible_pairs - same, eligible_wins, eligible_ties - same),
        "one_eligible": one,
        "neither_eligible": tally(p_other, n_other),
    }
    total = int(positive.sum()) * int((~positive).sum())
    assert tuple(sum(parts) for parts in zip(*counts.values())) == tally(scores[positive], scores[~positive])
    np.testing.assert_allclose(
        (eligible_wins + eligible_ties / 2) / eligible_pairs,
        auroc(labels[eligible_rows], scores[eligible_rows]),
        rtol=0,
        atol=1e-14,
    )
    parts = {}
    for category, (pairs, wins, ties) in counts.items():
        assert 0 <= wins + ties <= pairs
        parts[category] = {
            "pairs": pairs,
            "wins": wins,
            "ties": ties,
            "pair_share": pairs / total,
            "signed_contribution": (wins + ties / 2 - pairs / 2) / total,
        }
    full = auroc(labels, scores)
    np.testing.assert_allclose(
        sum(part["signed_contribution"] for part in parts.values()), full - 0.5, rtol=0, atol=1e-14
    )
    return {
        "seed": seed,
        "full_pooled_auroc": full,
        "eligible_pooled_auroc": auroc(labels[eligible_rows], scores[eligible_rows]),
        "test_rows": len(labels),
        "eligible_drug_groups": int(both_labels.sum()),
        "groups_with_at_least_two_per_label": int(higher_support.sum()),
        "rows_in_groups_with_at_least_two_per_label": int(group_sizes[higher_support].sum()),
        "pairs_in_groups_with_at_least_two_per_label": int((pos[higher_support] * neg[higher_support]).sum()),
        "all_same_drug_pairs": same,
        "full_pooled_pairs": total,
        "pair_classes": parts,
    }


def summarize(splits):
    def mean_range(values):
        return {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}

    return {
        "full_pooled_auroc": mean_range([split["full_pooled_auroc"] for split in splits]),
        "full_pooled_auroc_above_half": mean_range([split["full_pooled_auroc"] - 0.5 for split in splits]),
        "eligible_pooled_auroc": mean_range([split["eligible_pooled_auroc"] for split in splits]),
        "eligible_drug_split_groups": sum(split["eligible_drug_groups"] for split in splits),
        "drug_split_groups_with_at_least_two_per_label": sum(
            split["groups_with_at_least_two_per_label"] for split in splits
        ),
        "pairs_in_groups_with_at_least_two_per_label": sum(
            split["pairs_in_groups_with_at_least_two_per_label"] for split in splits
        ),
        "all_same_drug_pairs": sum(split["all_same_drug_pairs"] for split in splits),
        "pair_classes": {
            category: {
                metric: mean_range([split["pair_classes"][category][metric] for split in splits])
                for metric in ("pair_share", "signed_contribution")
            }
            for category in CLASSES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PAPER / "evidence", help="Evidence directory or original replay ZIP")
    parser.add_argument(
        "--output", type=Path, default=PAPER / "replay-output/bindingdb_strict_l2_partition.json"
    )
    args = parser.parse_args()
    source = nullcontext(args.archive) if args.archive.is_dir() else ZipFile(args.archive)
    with source as archive:
        splits = [split_partition(archive, seed) for seed in range(5)]
    archive_name = args.archive.name
    if args.archive.is_dir():
        provenance = json.loads((args.archive / "archive_provenance.json").read_text(encoding="utf-8"))
        archive_name = provenance["source_archive"]
        archive_sha256 = provenance["source_archive_sha256"]
    else:
        with args.archive.open("rb") as archive_bytes:
            archive_sha256 = file_digest(archive_bytes, "sha256").hexdigest()
    result = {
        "archive": archive_name,
        "archive_sha256": archive_sha256,
        "numpy_version": np.__version__,
        "design": "Fixed BindingDB cold-target test rows, test labels, and strict L2 scores.",
        "classification": "Same-drug pairs form a separate class. Across-drug pairs are classified by the number of eligible endpoint drugs. Eligibility requires both observed test labels within the drug and split.",
        "signed_contribution": "(wins + 0.5 * ties - 0.5 * class pair count) / full pooled pair count",
        "aggregation": "Compute each fraction or contribution within a split, then give each split equal weight. Drug–split support counts sum over splits.",
        "split_results": splits,
        "summary": summarize(splits),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
