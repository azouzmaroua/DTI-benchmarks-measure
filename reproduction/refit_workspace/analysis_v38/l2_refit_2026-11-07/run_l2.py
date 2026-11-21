"""Fit recovered and strictly cross-fitted L2 on the paper's 80 splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = ROOT.parent / "evidence"
DATASETS = ("bindingdb", "biosnap", "human", "celegans")
PROTOCOLS = ("cold_target", "random", "cold_drug", "cold_pair")
SEEDS = range(5)
SOURCE_BLOB = "1a457e8f17f4c6334e49f4bdfd124276a77b43ce"
sys.path.append(str(ROOT / "analysis_v37/scripts"))
import identity_ladder as original


def level2_strict(train, val, test, seed):
    """Use the inner fit prior for unseen entities in that inner holdout."""
    train_features = np.empty((len(train), 6))
    for fit_idx, heldout_idx in original.KFold(5, shuffle=True, random_state=seed).split(train):
        fit = train.iloc[fit_idx]
        fit_prior = float(fit.label.mean())
        fit_stats = original.stats(fit, fit_prior)
        train_features[heldout_idx] = original.feats(train.iloc[heldout_idx], fit_stats, fit_prior)

    prior = float(train.label.mean())
    stats = original.stats(train, prior)
    model = original.HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, early_stopping=False, random_state=seed
    )
    model.fit(train_features, train.label)
    val_scores = model.predict_proba(original.feats(val, stats, prior))[:, 1]
    test_scores = model.predict_proba(original.feats(test, stats, prior))[:, 1]
    val_auc = original.auroc(val.label, val_scores)
    return test_scores, 0.5 if val_auc is None else val_auc


def verify_rows(test, pack, name):
    row_ids = np.array([
        hashlib.sha256(f"{drug}\t{target}".encode()).hexdigest()
        for drug, target in zip(test.drug, test.target)
    ])
    for column, actual in (
        ("label", test.label.to_numpy()),
        ("drug", np.array([original.entity_id(x) for x in test.drug], dtype="S12")),
        ("target", np.array([original.entity_id(x) for x in test.target], dtype="S12")),
        ("row_id", row_ids),
    ):
        if not np.array_equal(actual, pack[column]):
            raise ValueError(f"{name}: mismatched ordered test {column}")


def run_dataset(dataset, out, inputs_root):
    from l2_refit_evaluation import evaluate

    original.ROOT = inputs_root

    ladder = json.loads((EVIDENCE / "identity_ladder.json").read_text())
    manifest = json.loads((EVIDENCE / "score_pack_manifest.json").read_text())["files"]
    splits, endpoints = [], []
    with threadpool_limits(limits=1):
        for protocol in PROTOCOLS:
            for seed in SEEDS:
                name = f"{dataset}_{protocol}_s{seed}"
                tags = {"dataset": dataset, "protocol": protocol, "seed": seed}
                expected = ladder[f"{dataset}/{protocol}"][str(seed)]
                frames = original.draw(dataset, protocol, seed)
                fold_hashes = [original.fold_hash(frame) for frame in frames]
                sizes = [len(frame) for frame in frames]
                if fold_hashes != expected["fold_sha256"] or sizes != expected["n"]:
                    raise ValueError(f"{name}: reconstructed outer folds differ from the archive")

                train, val, test = frames
                path = EVIDENCE / "scores" / f"{name}.npz"
                pack_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if pack_hash != manifest[path.name]["packed_sha256"]:
                    raise ValueError(f"{name}: retained score file hash mismatch")
                with np.load(path, allow_pickle=False) as pack:
                    verify_rows(test, pack, name)
                    historical, historical_val, _ = original.level2(train, val, test, seed)
                    strict, strict_val = level2_strict(train, val, test, seed)
                    historical_test = original.auroc(test.label, historical)
                    strict_test = original.auroc(test.label, strict)
                    historical_test = 0.5 if historical_test is None else historical_test
                    strict_test = 0.5 if strict_test is None else strict_test
                    historical_packed = historical.astype(pack["L2"].dtype)
                    np.savez_compressed(
                        out / "scores" / path.name,
                        row_id=pack["row_id"], label=pack["label"], drug=pack["drug"],
                        target=pack["target"], L2_historical=historical, L2_strict=strict,
                    )
                    historical_exact = bool(np.array_equal(historical_packed, pack["L2"]))
                    for source, metrics in evaluate(
                        pack, {"L2_historical": historical_packed, "L2_strict": strict},
                        conditional=(protocol == "cold_target"),
                    ).items():
                        endpoints.append({**tags, "source": source, **metrics})

                splits.append({
                    **tags,
                    **dict(zip(("train_rows", "validation_rows", "test_rows"), sizes)),
                    **dict(zip(("train_sha256", "validation_sha256", "test_sha256"), fold_hashes)),
                    "retained_pack_sha256": pack_hash,
                    "retained_validation_auroc": expected["val"]["L2"],
                    "historical_validation_auroc": historical_val,
                    "strict_validation_auroc": strict_val,
                    "retained_test_auroc": expected["test"]["L2"],
                    "historical_test_auroc": historical_test,
                    "strict_test_auroc": strict_test,
                    "historical_float32_scores_exact": historical_exact,
                    "strict_minus_historical_test_auroc": strict_test - historical_test,
                    "strict_max_absolute_score_change": float(np.max(np.abs(strict - historical))),
                })
                print(f"{name} historical={historical_test:.6f} strict={strict_test:.6f} "
                      f"archived_scores_exact={historical_exact}", flush=True)
    return splits, endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--inputs-root", type=Path, default=ROOT.parents[1],
                        help="Repository root containing the benchmark CSV inputs")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("Use a positive job count and list each dataset once")
    source = (HERE / "identity_ladder.py").read_bytes()
    git_header = f"blob {len(source)}\0".encode()
    if hashlib.sha1(git_header + source).hexdigest() != SOURCE_BLOB:
        raise ValueError("Recovered identity-ladder source differs from the Git blob")
    inputs_root = args.inputs_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True)
    (out / "scores").mkdir()
    if args.jobs == 1:
        results = [run_dataset(dataset, out, inputs_root) for dataset in args.datasets]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(args.datasets))) as pool:
            jobs = [pool.submit(run_dataset, dataset, out, inputs_root) for dataset in args.datasets]
            results = [job.result() for job in jobs]

    splits = pd.DataFrame([row for records, _ in results for row in records])
    endpoints = pd.DataFrame([row for _, records in results for row in records])
    splits.to_csv(out / "split_metrics.csv", index=False)
    endpoints.to_csv(out / "endpoints_by_split.csv", index=False)
    metric_cols = [col for col in endpoints if col.endswith("_auroc")]
    grouped = endpoints.groupby(["dataset", "protocol", "source"])[metric_cols]
    means = grouped.mean().join(grouped.count().add_suffix("_defined_splits"))
    means.to_csv(out / "endpoint_means.csv")
    errors = {
        phase: float(np.max(np.abs(splits[f"historical_{phase}_auroc"]
                                  - splits[f"retained_{phase}_auroc"])))
        for phase in ("validation", "test")
    }
    audit = {
        "recovered_source_git_blob": SOURCE_BLOB,
        "recovered_source_sha256": hashlib.sha256(source).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "scikit_learn": sklearn.__version__, "numerical_threads_per_job": 1},
        "historical_fit": "Recovered L2 function, including full outer-training prior for unseen inner-holdout entities.",
        "strict_fit": "Same estimator and folds, with inner-fitting-partition prior for unseen inner-holdout entities.",
        "splits_with_verified_membership_and_ordered_test_rows": len(splits),
        "historical_splits_with_exact_archived_float32_scores": int(splits.historical_float32_scores_exact.sum()),
        "historical_max_absolute_archived_auroc_error": errors,
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
