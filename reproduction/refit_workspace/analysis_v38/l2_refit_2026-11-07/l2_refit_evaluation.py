"""Evaluate refitted and retained scores on the same held-out DTI rows."""

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import roc_auc_score


RETAINED_SOURCES = ("L0", "L1", "L2", "lr", "gbt", "esm_mlp", "DrugBAN", "MolTrans")


def evaluate(pack, scores, *, conditional=True):
    """Return test endpoints keyed by source.

    ``pack`` is a JBI test score pack, and ``scores`` is either a vector in pack
    row order (named ``refit``) or a mapping of names to such vectors. When
    ``conditional`` is true, each row includes support counts and three
    conditional AUROCs. Undefined conditional AUROCs are represented by None.
    """
    labels = np.asarray(pack["label"])
    if labels.ndim != 1 or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Test labels must be a one-dimensional vector with both binary classes")

    candidates = dict(scores) if isinstance(scores, Mapping) else {"refit": scores}
    overlapping = candidates.keys() & set(RETAINED_SOURCES)
    if overlapping:
        raise ValueError(f"Refit names overlap retained sources: {sorted(overlapping)}")
    sources = {name: pack[name] for name in RETAINED_SOURCES if name in pack}
    sources.update(candidates)
    support = {"test_rows": len(labels)}

    if conditional:
        drugs = np.asarray(pack["drug"])
        if drugs.shape != labels.shape:
            raise ValueError("Test drugs must align with test labels")
        order = np.argsort(drugs, kind="stable")
        sorted_drugs = drugs[order]
        same_drug = sorted_drugs[1:] == sorted_drugs[:-1]
        boundaries = np.flatnonzero(~same_drug) + 1
        groups = []
        weights = []
        for group in np.split(order, boundaries):
            positive = labels[group] == 1
            if positive.any() and not positive.all():
                positives, negatives = group[positive], group[~positive]
                groups.append((positives, negatives))
                weights.append(len(positives) * len(negatives))
        eligible = np.concatenate([rows for group in groups for rows in group]) if groups else np.empty(0, dtype=int)
        support.update(
            test_drugs=len(boundaries) + 1,
            eligible_rows=len(eligible),
            eligible_drugs=len(groups),
            eligible_row_fraction=len(eligible) / len(labels),
            within_drug_positive_negative_pairs=sum(weights),
        )

    results = {}
    for name, values in sources.items():
        values = np.asarray(values)
        if values.shape != labels.shape or not np.isfinite(values).all():
            raise ValueError(f"{name} must supply one finite score per test row")
        row = {**support, "pooled_auroc": float(roc_auc_score(labels, values))}
        if conditional:
            sorted_values = values[order]
            row.update(
                eligible_pooled_auroc=None,
                within_drug_macro_auroc=None,
                within_drug_pair_weighted_auroc=None,
                constant_within_all_test_drugs=bool(
                    np.all(sorted_values[1:][same_drug] == sorted_values[:-1][same_drug])
                ),
            )
            if groups:
                within_aucs = []
                for (positives, negatives), weight in zip(groups, weights):
                    negative_scores = np.sort(values[negatives])
                    positive_scores = values[positives]
                    strict_wins = np.searchsorted(negative_scores, positive_scores, side="left")
                    wins_with_ties = np.searchsorted(negative_scores, positive_scores, side="right")
                    within_aucs.append(float((strict_wins + wins_with_ties).sum()) / (2 * weight))
                row.update(
                    eligible_pooled_auroc=float(roc_auc_score(labels[eligible], values[eligible])),
                    within_drug_macro_auroc=float(np.mean(within_aucs)),
                    within_drug_pair_weighted_auroc=float(np.average(within_aucs, weights=weights)),
                )
        results[name] = row
    return results
