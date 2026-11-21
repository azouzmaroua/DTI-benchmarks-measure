"""Replay the cold-target controls and eligible-drug support from saved scores.

Run with --write to regenerate Supplementary Tables S14 and S15 and their CSVs.
Without --write, verify that the published artifacts agree with the replay.
"""
import argparse
import hashlib
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from review_score_diagnostics import auroc as roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
DATASETS = {
    "human": "Human",
    "celegans": r"\textit{C. elegans}",
    "biosnap": "BioSNAP",
    "bindingdb": "BindingDB",
}
ENDPOINTS = ["full", "eligible", "macro", "weighted"]


def replay():
    manifest = json.loads((EVIDENCE / "score_pack_manifest.json").read_text())
    ladder = json.loads((EVIDENCE / "identity_ladder.json").read_text())
    expected = pd.read_csv(EVIDENCE / "L2_constancy_by_split.csv").set_index(["dataset", "seed"])
    scores, support = [], []
    for dataset in DATASETS:
        for seed in range(5):
            name = f"{dataset}_cold_target_s{seed}.npz"
            path = EVIDENCE / "scores" / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == manifest["files"][name]["packed_sha256"]
            with np.load(path, allow_pickle=False) as arrays:
                labels, drugs = arrays["label"], arrays["drug"]
                order = np.argsort(drugs, kind="stable")
                sorted_drugs = drugs[order]
                boundaries = np.flatnonzero(sorted_drugs[1:] != sorted_drugs[:-1]) + 1
                groups = [g for g in np.split(order, boundaries) if 0 < labels[g].sum() < len(g)]
                eligible = np.concatenate(groups) if groups else np.array([], dtype=int)
                weights = []
                for g in groups:
                    n_pos = int(labels[g].sum())
                    n_neg = len(g) - n_pos
                    weights.append(n_pos * n_neg)
                    support.append((dataset, seed, drugs[g[0]].hex(), len(g), n_pos, n_neg, weights[-1]))
                observed = expected.loc[dataset, seed]
                assert len(groups) == observed.eligible_drugs
                assert sum(weights) == observed.within_drug_positive_negative_pairs
                for level in ("L0", "L1"):
                    s = arrays[level]
                    full = roc_auc_score(labels, s)
                    ladder_full = ladder[f"{dataset}/cold_target"][str(seed)]["test"][level]
                    if level == "L0":
                        assert abs(full - ladder_full) < 1e-12
                    aucs = [
                        .5 if np.ptp(s[g]) == 0 else roc_auc_score(labels[g], s[g])
                        for g in groups
                    ]
                    scores.append((
                        dataset, seed, level, full,
                        roc_auc_score(labels[eligible], s[eligible]) if groups else np.nan,
                        np.mean(aucs) if groups else np.nan,
                        np.average(aucs, weights=weights) if groups else np.nan,
                        ladder_full,
                    ))
    controls = pd.DataFrame(scores, columns=[
        "dataset", "seed", "control", *ENDPOINTS, "ladder_full_auroc",
    ])
    drug_counts = pd.DataFrame(support, columns=[
        "dataset", "seed", "drug_key_hex", "targets", "positive", "negative", "comparisons",
    ])
    return controls, drug_counts


def summarize_support(support):
    return support.groupby(["dataset", "seed"], as_index=False).agg(
        eligible_drugs=("drug_key_hex", "size"),
        eligible_rows=("targets", "sum"),
        positives=("positive", "sum"),
        negatives=("negative", "sum"),
        comparisons=("comparisons", "sum"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write regenerated CSVs here after comparison")
    args = parser.parse_args()
    controls, support = replay()
    products = {
        "evidence/cold_target_control_seed_results.csv": controls.to_csv(
            index=False, float_format="%.15g", lineterminator="\n",
        ),
        "evidence/cold_target_support_by_split.csv": summarize_support(support).to_csv(
            index=False, lineterminator="\n",
        ),
    }
    for name, content in products.items():
        path = ROOT / name
        pd.testing.assert_frame_equal(
            pd.read_csv(StringIO(content)), pd.read_csv(path), check_exact=False,
            rtol=0, atol=1e-12, obj=name,
        )
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / path.name).write_text(content, encoding="utf-8", newline="\n")
    print(f"PASS: {len(controls)} L0/L1 split records and {len(support)} eligible-drug records across 20 cold-target splits.")
    l1 = controls.loc[controls.control == "L1"]
    delta = (l1.full - l1.ladder_full_auroc).abs()
    print(f"Packed L1 differs from the scalar ladder on {(delta > 1e-12).sum()}/20 splits, max {delta.max():.8g}.")


if __name__ == "__main__":
    main()
