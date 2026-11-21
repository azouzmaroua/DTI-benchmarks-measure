"""Replay the fixed-score BindingDB resampling and BioSNAP rank checks."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


MODELS = ("lr", "gbt", "esm_mlp", "DrugBAN", "MolTrans")
DRAWS = 1000
BASE_SEED = 20261111
PAPER = Path(__file__).resolve().parents[1]


def archive_scores(archive, name, refit=False):
    if isinstance(archive, Path):
        folder = archive / ("refits/scores" if refit else "scores")
        with np.load(folder / f"{name}.npz", allow_pickle=False) as file:
            return dict(file)

    candidates = [
        n for n in archive.namelist()
        if n.endswith("/scores/" + name + ".npz")
        and ("/results/scores/" in n if refit else "/evidence/scores/" in n)
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one score pack for {name}, refit={refit}: {candidates}")
    with np.load(BytesIO(archive.read(candidates[0])), allow_pickle=False) as file:
        return dict(file)


def midranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def auroc(labels, scores):
    positive = labels == 1
    p = int(positive.sum())
    n = len(labels) - p
    if not p or not n:
        return np.nan
    return float((midranks(scores)[positive].sum() - p * (p + 1) / 2) / (p * n))


def rank_correlation(a, b):
    return float(np.corrcoef(midranks(a), midranks(b))[0, 1])


def summarize_draws(aucs, observed):
    aucs = aucs[np.isfinite(aucs).all(axis=1)]
    l2 = aucs[:, 0]
    return {
        "valid_draws": len(l2),
        "strict_l2_mean": float(l2.mean()),
        "strict_l2_quantiles_025_975": np.quantile(l2, [0.025, 0.975]).tolist(),
        "strict_l2_at_or_below_eligible": int((l2 <= observed).sum()),
        "all_five_models_above_strict_l2": int(np.all(aucs[:, 1:] > l2[:, None], axis=1).sum()),
    }


def bindingdb(archive, seed):
    name = f"bindingdb_cold_target_s{seed}"
    pack = archive_scores(archive, name)
    refit = archive_scores(archive, name, refit=True)
    for key in ("row_id", "label", "drug", "target"):
        np.testing.assert_array_equal(pack[key], refit[key])
    y, drug = pack["label"], pack["drug"]
    score = refit["L2_strict"]
    vectors = np.column_stack([score, *(pack[m] for m in MODELS)])
    assert np.isfinite(vectors).all()
    order = np.argsort(drug, kind="stable")
    edges = np.flatnonzero(drug[order][1:] != drug[order][:-1]) + 1
    groups = np.split(order, edges)
    positive = np.array([y[rows].sum() for rows in groups])
    sizes = np.array([len(rows) for rows in groups])
    group_score = np.array([score[rows[0]] for rows in groups])
    assert all(np.all(score[rows] == v) for rows, v in zip(groups, group_score))
    eligible = (positive > 0) & (positive < sizes)
    eligible_rows = np.concatenate([rows for rows, keep in zip(groups, eligible) if keep])
    eligible_size_counts = Counter(sizes[eligible])
    pools = defaultdict(list)
    for i, n in enumerate(sizes):
        pools[n].append(i)

    def score_subset(indices):
        return [auroc(y[indices], q[indices]) for q in vectors.T]

    all_auc = score_subset(np.arange(len(y)))
    eligible_auc = score_subset(eligible_rows)
    rng_rows = np.random.default_rng(BASE_SEED + seed)
    rng_groups = np.random.default_rng(BASE_SEED + 100 + seed)
    row_draws = []
    group_draws = []
    for _ in range(DRAWS):
        row_draws.append(score_subset(rng_rows.choice(len(y), len(eligible_rows), replace=False)))
        selected = [
            groups[i]
            for size, count in sorted(eligible_size_counts.items())
            for i in rng_groups.choice(pools[size], count, replace=False)
        ]
        group_rows = np.concatenate(selected)
        assert len(group_rows) == len(eligible_rows)
        group_draws.append(score_subset(group_rows))

    fractions = positive / sizes
    pair_counts = positive[eligible] * (sizes[eligible] - positive[eligible])
    assert len(pair_counts)
    return {
        "seed": seed,
        "eligible_rows": len(eligible_rows),
        "full_auroc": dict(zip(("strict_l2", *MODELS), all_auc)),
        "eligible_auroc": dict(zip(("strict_l2", *MODELS), eligible_auc)),
        "random_rows": summarize_draws(np.array(row_draws), eligible_auc[0]),
        "random_drugs_matched_on_row_count": summarize_draws(np.array(group_draws), eligible_auc[0]),
        "all_drugs_score_vs_positive_fraction_spearman": rank_correlation(group_score, fractions),
        "eligible_drugs_score_vs_positive_fraction_spearman": rank_correlation(group_score[eligible], fractions[eligible]),
        "eligible_drug_scores_q1_median_q3": np.quantile(group_score[eligible], [0.25, 0.5, 0.75]).tolist(),
        "ineligible_drug_scores_q1_median_q3": np.quantile(group_score[~eligible], [0.25, 0.5, 0.75]).tolist(),
        "macro_weight_on_single_comparison_drugs": float((pair_counts == 1).mean()),
        "pair_weight_on_single_comparison_drugs": float((pair_counts == 1).sum() / pair_counts.sum()),
    }


def biosnap(archive, seed):
    pack = archive_scores(archive, f"biosnap_random_s{seed}")
    a, b = pack["gbt"], pack["MolTrans"]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return {
        "seed": seed,
        "gbt_auroc": auroc(pack["label"], a),
        "moltrans_auroc": auroc(pack["label"], b),
        "rank_correlation": rank_correlation(a, b),
        "gbt_distinct_scores": int(np.unique(a).size),
        "moltrans_distinct_scores": int(np.unique(b).size),
        "test_rows": len(a),
        "identical_scores": bool(np.array_equal(a, b)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=PAPER / "evidence", help="Evidence directory or original replay ZIP")
    parser.add_argument("--output", type=Path, default=PAPER / "replay-output/review_score_diagnostics.json")
    args = parser.parse_args()
    source = nullcontext(args.archive) if args.archive.is_dir() else ZipFile(args.archive)
    with source as archive:
        result = {
            "numpy_version": np.__version__,
            "base_seed": BASE_SEED,
            "draws_per_split_per_scheme": DRAWS,
            "bindingdb_cold_target": [bindingdb(archive, seed) for seed in range(5)],
            "biosnap_random": [biosnap(archive, seed) for seed in range(5)],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
