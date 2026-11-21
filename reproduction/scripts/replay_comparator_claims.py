"""Recompute paired comparator margins from the manuscript's evidence archive.

Run against the bundled evidence, or pass a reproduction folder with --root. Use
--out to save full-precision source data for the comparator table and figure.
The saved validation AUROCs determine selection. Test AUROCs use matched
score arrays when available and the archived external means otherwise.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from review_score_diagnostics import auroc as roc_auc_score


KEYS = ["dataset", "protocol", "seed"]
CELL = ["dataset", "protocol", "model"]
PRIMARY = ("lr", "gbt", "esm_mlp")
EXTERNAL = ("DrugBAN", "MolTrans")
CANDIDATES = ("L0", "L1", "L2")


def replay(root):
    evidence = root / "evidence"
    refits = evidence / "refits"
    provenance = json.loads((evidence / "archive_provenance.json").read_text(encoding="utf-8"))
    ladder = json.loads((evidence / "identity_ladder.json").read_text(encoding="utf-8"))
    manifest = json.loads((evidence / "score_pack_manifest.json").read_text(encoding="utf-8"))
    refit_metrics = pd.read_csv(refits / "split_metrics.csv").set_index(KEYS)
    assert refit_metrics.index.is_unique
    references, predictions = [], []
    for cell, splits in ladder.items():
        dataset, protocol = cell.split("/")
        for index, archived in splits.items():
            seed = int(index)
            tags = dict(zip(KEYS, (dataset, protocol, seed)))
            name = f"{dataset}_{protocol}_s{seed}.npz"
            score_file = evidence / "scores" / name
            refit = refit_metrics.loc[(dataset, protocol, seed)]
            assert hashlib.sha256(score_file.read_bytes()).hexdigest() == manifest["files"][name]["packed_sha256"], name

            refit_file = refits / "scores" / name
            assert hashlib.sha256(refit_file.read_bytes()).hexdigest() == provenance["refit_score_sha256"][name], name
            with np.load(score_file, allow_pickle=False) as scores, np.load(refit_file, allow_pickle=False) as fitted:
                for key in ("row_id", "label", "drug", "target"):
                    np.testing.assert_array_equal(scores[key], fitted[key], err_msg=f"{name} {key}")
                labels = scores["label"]
                np.testing.assert_array_equal(scores["L2"], fitted["L2_historical"].astype(scores["L2"].dtype), err_msg=name)
                strict_test = roc_auc_score(labels, fitted["L2_strict"])
                np.testing.assert_allclose(strict_test, refit.strict_test_auroc, rtol=0, atol=1e-12, err_msg=name)
                for model in (*PRIMARY, *EXTERNAL):
                    if model in scores:
                        predictions.append({**tags, "model": model, "auroc": roc_auc_score(labels, scores[model])})

            historical = max(CANDIDATES, key=archived["val"].get)
            assert historical == archived["ceiling"], name
            strict_validation = {**archived["val"], "L2": refit.strict_validation_auroc}
            strict = max(CANDIDATES, key=strict_validation.get)
            references.append({**tags, "historical_selected": historical, "strict_selected": strict,
                               "l0_test": archived["test"]["L0"], "historical_test": archived["test"][historical],
                               "strict_test": strict_test if strict == "L2" else archived["test"][strict]})

    refs = pd.DataFrame(references)
    scores = pd.DataFrame(predictions)
    assert len(refs) == len(refit_metrics) == 80
    assert (refs.historical_selected != refs.strict_selected).sum() == 8
    primary = scores[scores.model.isin(PRIMARY) & (scores.protocol != "cold_pair")].merge(refs, on=KEYS, validate="many_to_one")
    assert len(primary) == 180
    primary["margin_l0"] = primary.auroc - primary.l0_test
    primary["margin_historical"] = primary.auroc - primary.historical_test
    primary["margin_strict"] = primary.auroc - primary.strict_test
    margins = ["margin_l0", "margin_historical", "margin_strict"]
    cells = primary.groupby(CELL)[["auroc", *margins]].mean()
    assert len(cells) == 36

    def reversals(averages, margin):
        return (averages.margin_l0 * averages[margin]) < 0

    expected = pd.read_csv(evidence / "comparator_sign_changes.csv").set_index(CELL)
    for name in ("historical", "strict"):
        margin = f"margin_{name}"
        cells[f"reversal_{name}"] = reversals(cells, margin)
        for seed in range(5):
            omitted = primary[primary.seed != seed].groupby(CELL)[margins].mean()
            cells[f"reversal_{name}_omit_{seed}"] = reversals(omitted, margin)
        columns = [f"reversal_{name}", *(f"reversal_{name}_omit_{seed}" for seed in range(5))]
        assert cells.loc[cells[columns[0]]].index.difference(expected.index).empty
        assert list(cells[columns].sum()) == [6, 6, 6, 5, 6, 6], name
        assert cells[columns].all(axis=1).sum() == 5, name

    external = pd.read_csv(evidence / "neural_results_updated.csv")
    external = external[external.protocol != "cold_pair"].copy()
    assert len(external) == 24 and external.analysis_n.eq(5).all()
    paired = scores[scores.model.isin(EXTERNAL)].groupby(CELL).auroc.agg(available_pair_scores="size", packed_auroc="mean").reset_index()
    ref_means = refs.groupby(["dataset", "protocol"])[["l0_test", "historical_test"]].mean().reset_index()
    external = external.merge(ref_means, on=["dataset", "protocol"], validate="many_to_one")
    external = external.merge(paired, on=CELL, how="left", validate="one_to_one")
    external["available_pair_scores"] = external.available_pair_scores.fillna(0).astype(int)
    complete = external[external.available_pair_scores.eq(5)]
    np.testing.assert_allclose(complete.packed_auroc, complete.mean_auroc, rtol=0, atol=1e-12)
    external["margin_l0"] = external.mean_auroc - external.l0_test
    external["margin_historical"] = external.mean_auroc - external.historical_test
    np.testing.assert_allclose(external.margin_historical, external.mean_margin, rtol=0, atol=1e-12)
    external["reversal_historical"] = reversals(external, "margin_historical")
    assert external.reversal_historical.sum() == 4
    return refs, primary, cells.reset_index(), external


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="New directory for comparator source-data CSVs")
    args = parser.parse_args()
    records = replay(args.root)
    print("PASS: 80 aligned score packs, 8 changed reference selections, 6/36 primary reversals with 5 surviving every split omission under either L2 fit, and 10/60 expanded historical reversals.")
    if args.out:
        args.out.mkdir(parents=True)
        for filename, data in zip(("selected_references", "primary_split_margins", "primary_cell_margins", "external_cell_margins"), records):
            data.to_csv(args.out / f"{filename}.csv", index=False)


if __name__ == "__main__":
    main()
