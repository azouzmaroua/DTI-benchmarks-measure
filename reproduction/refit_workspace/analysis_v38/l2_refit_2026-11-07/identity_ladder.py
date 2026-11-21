"""Identity-only ladder (PROTOCOL_v1 section 4) on the existing split protocols.

For every dataset x protocol x seed this script redraws the split with the same code the models used
(pharmunit.data.prepare_splits), fits three feature-free references on the training fold, selects the
identity ceiling on validation, and saves per-pair test scores plus fold hashes.

    L0  lookup reference of v36 (drug / target / product smoothed rate, k = 5; family and orientation on validation)
    L1  additive identity logistic regression (one-hot drug + one-hot target), C chosen on validation
    L2  entity-history gradient boosting on six per-pair features, out-of-fold within training

Usage (repository root):
    OPENBLAS_NUM_THREADS=1 python -I analysis_v37/scripts/identity_ladder.py --out analysis_v37/out
No benchmark file or run artifact is modified.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torchfree  # noqa: E402,F401  (must precede pharmunit.data: avoids importing torch)
from pharmunit.config import Config  # noqa: E402
from pharmunit.data import prepare_splits  # noqa: E402
import entity_purity as ep  # noqa: E402  (L0 is computed with the v36 functions themselves)

PSEUDO = 5.0
C_GRID = (0.01, 0.1, 1.0, 10.0)


def auroc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, float)
    if len(np.unique(y)) < 2 or np.allclose(s, s[0]):
        return None
    return float(roc_auc_score(y, s))


def draw(dataset: str, split_mode: str, seed: int):
    root = ROOT / "datasets" / dataset / "random"
    cfg = Config(dataset=dataset, protocol="random", train_file=str(root / "train.csv"),
                 val_file=str(root / "val.csv"), test_file=str(root / "test.csv"), scorer_protein="esm",
                 p2rank_dir="", split_mode=split_mode, seed=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        train, val, test, _ = prepare_splits(cfg, seed=seed)
    return [f[["drug", "target", "label"]].reset_index(drop=True) for f in (train, val, test)]


def entity_id(s: str) -> str:
    """Compact, split-independent identifier: first 12 hex digits of the SHA-1 of the SMILES or sequence."""
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def fold_hash(f: pd.DataFrame) -> str:
    keys = sorted((f["drug"] + "\t" + f["target"] + "\t" + f["label"].astype(str)).tolist())
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


# ---------------- L0 ----------------
def level0(train, val, test):
    prior = float(train["label"].mean())
    s_va, s_te = ep._scores(train, val, prior), ep._scores(train, test, prior)
    best, choice = None, None
    for fam in ep.FAMILIES:
        a = auroc(val["label"], s_va[fam])
        if a is None:
            continue
        v = max(a, 1 - a)
        if best is None or v > best:
            best, choice = v, (fam, 1.0 if a >= 0.5 else -1.0)
    if choice is None:
        return np.full(len(test), prior), 0.5, "constant"
    fam, sign = choice
    return sign * s_te[fam], best, f"{fam}{'+' if sign > 0 else '-'}"


# ---------------- L1 ----------------
def onehot(frames, train):
    drugs = {d: i for i, d in enumerate(sorted(train["drug"].unique()))}
    targets = {t: i for i, t in enumerate(sorted(train["target"].unique()))}
    out = []
    for f in frames:
        rows = np.arange(len(f))
        di = f["drug"].map(drugs)
        ti = f["target"].map(targets)
        md, mt = di.notna().to_numpy(), ti.notna().to_numpy()
        A = sparse.csr_matrix((np.ones(md.sum()), (rows[md], di[md].astype(int))), shape=(len(f), len(drugs)))
        B = sparse.csr_matrix((np.ones(mt.sum()), (rows[mt], ti[mt].astype(int))), shape=(len(f), len(targets)))
        out.append(sparse.hstack([A, B]).tocsr())
    return out


def level1(train, val, test, seed):
    Xtr, Xva, Xte = onehot((train, val, test), train)
    best = (None, None, None)
    for C in C_GRID:
        m = LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=seed)
        m.fit(Xtr, train["label"])
        a = auroc(val["label"], m.decision_function(Xva))
        if a is not None and (best[0] is None or a > best[0]):
            best = (a, C, m)
    if best[2] is None:
        return np.zeros(len(test)), 0.5, "constant"
    return best[2].decision_function(Xte), best[0], f"C={best[1]}"


# ---------------- L2 ----------------
def stats(fit: pd.DataFrame, prior: float):
    out = {}
    for col in ("drug", "target"):
        g = fit.groupby(col)["label"].agg(["sum", "size"])
        out[col] = ((g["sum"] + PSEUDO * prior) / (g["size"] + PSEUDO), g["size"], g["sum"])
    return out


def feats(frame: pd.DataFrame, st, prior: float) -> np.ndarray:
    cols = []
    for col in ("drug", "target"):
        rate, count, pos = st[col]
        cols += [frame[col].map(rate).fillna(prior), frame[col].map(count).fillna(0),
                 frame[col].map(pos).fillna(0)]
    return np.column_stack([c.to_numpy(float) for c in cols])


def level2(train, val, test, seed):
    prior = float(train["label"].mean())
    Ftr = np.zeros((len(train), 6))
    for fit_idx, oof_idx in KFold(5, shuffle=True, random_state=seed).split(train):
        part = train.iloc[fit_idx]
        Ftr[oof_idx] = feats(train.iloc[oof_idx], stats(part, float(part["label"].mean())), prior)
    st = stats(train, prior)
    Fva, Fte = feats(val, st, prior), feats(test, st, prior)
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=seed)
    m.fit(Ftr, train["label"])
    s_va, s_te = m.predict_proba(Fva)[:, 1], m.predict_proba(Fte)[:, 1]
    a = auroc(val["label"], s_va)
    return s_te, (0.5 if a is None else a), "hgb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["human", "celegans", "biosnap", "bindingdb"])
    ap.add_argument("--split-modes", nargs="+", default=["random", "cold_drug", "cold_target", "cold_pair"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="analysis_v37/out")
    a = ap.parse_args()
    out_dir = ROOT / a.out
    (out_dir / "ladder_scores").mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "identity_ladder.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {}
    for ds in a.datasets:
        for sm in a.split_modes:
            key = f"{ds}/{sm}"
            results.setdefault(key, {})
            for seed in a.seeds:
                if str(seed) in results[key]:
                    continue
                t0 = time.time()
                train, val, test = draw(ds, sm, seed)
                y = test["label"].to_numpy()
                s0, v0, c0 = level0(train, val, test)
                s1, v1, c1 = level1(train, val, test, seed)
                s2, v2, c2 = level2(train, val, test, seed)
                vals = {"L0": v0, "L1": v1, "L2": v2}
                ceiling = max(vals, key=lambda k: vals[k])
                scores = {"L0": s0, "L1": s1, "L2": s2}
                row = {"n": [len(train), len(val), len(test)],
                       "fold_sha256": [fold_hash(f) for f in (train, val, test)],
                       "val": vals, "choice": {"L0": c0, "L1": c1, "L2": c2},
                       "test": {k: (auroc(y, v) if auroc(y, v) is not None else 0.5) for k, v in scores.items()},
                       "ceiling": ceiling}
                row["test"]["ceiling"] = row["test"][ceiling]
                results[key][str(seed)] = row
                np.savez_compressed(out_dir / "ladder_scores" / f"{ds}_{sm}_s{seed}.npz",
                                    drug=np.array([entity_id(x) for x in test["drug"]], "S12"),
                                    target=np.array([entity_id(x) for x in test["target"]], "S12"),
                                    label=y.astype(np.int8),
                                    **{k: np.asarray(v, np.float32) for k, v in scores.items()})
                result_path.write_text(json.dumps(results, indent=1))
                t = row["test"]
                print(f"{key:22s} s{seed} L0 {t['L0']:.4f} L1 {t['L1']:.4f} L2 {t['L2']:.4f} "
                      f"ceiling={ceiling} {t['ceiling']:.4f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
