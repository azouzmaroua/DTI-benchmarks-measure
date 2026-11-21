"""Central configuration for PharmUnit-DTI. One dataclass, one place to change things.

DATA DEFAULTS POINT AT THE AUDITED DISTRIBUTION
-----------------------------------------------
`datasets/` holds the DrugBAN-format splits, which pass the verbatim-overlap
audit. `data_raw/*.txt` does NOT and must never be a training default. Measured
on data_raw with `scripts/audit_data.py`:

    Human       12.4% of test pairs appear verbatim in train
    C. elegans  18.8%
    Davis        3.2% of pairs, but 100.0% of test DRUGS are seen in training,
                 and 64 pairs carry contradictory labels (both 0 and 1)

Those files are retained as evidence for the leakage finding, not as input.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path


@dataclass
class Config:
    # ---- data
    dataset: str = "human"          # human | biosnap | bindingdb
    protocol: str = "random"        # random | cold | cluster
    train_file: str = "datasets/human/random/train.csv"
    val_file: str = "datasets/human/random/val.csv"
    test_file: str = "datasets/human/random/test.csv"

    # The ESM cache is keyed by SHA-1 of the sequence, so it is dataset-agnostic
    # and portable between machines. Relative by default so the project runs
    # anywhere; override with the PHARMUNIT_ESM_CACHE environment variable to
    # point at a cache living outside the project (e.g. AutoDL's data disk at
    # /root/autodl-tmp, where the system disk is too small to hold it).
    esm_cache_dir: str = field(
        default_factory=lambda: os.environ.get("PHARMUNIT_ESM_CACHE", "cache/esm"))
    p2rank_dir: str = ""            # empty -> pocket vector is all zeros

    # ---- split protocol
    #   'given'  = use the supplied files as-is. Audited for overlap on load;
    #              a warning fires if the files leak.
    #   the cold modes re-split from the pooled rows, entity-disjointly.
    split_mode: str = "given"       # given | random | cold_drug | cold_target | cold_pair
    split_val_frac: float = 0.10
    split_test_frac: float = 0.10
    cold_pair_cold_val: bool = False
    # Duplicate (drug, target) rows straddle folds and become verbatim leakage.
    # splits.py does NOT deduplicate despite an old docstring claiming it does,
    # so the pipeline does it here, before any split is drawn.
    deduplicate: bool = True
    drop_contradictory: bool = True  # pairs labelled both 0 and 1 (64 in Davis)

    # ---- features
    max_residues: int = 1000
    esm_dim: int = 1280             # 1280 = esm2_t33_650M | 640 = esm2_t30_150M
    segment_len: int = 8

    # ---- domain features entering the unit / segment REPRESENTATION
    #   scorer_drug:    'pharm'   = unit vector is [mean(atoms) | pharmacophore]
    #                   'learned' = [mean(atoms)] only -- the ablation that tests
    #                               whether the pharmacophore contributes at all
    #   scorer_protein: 'pocket'  = [mean(ESM) | pocket].  NOTE: with no P2Rank
    #                               cache the pocket channel is identically zero,
    #                               so 'pocket' and 'esm' are the same model.
    #                               Do not report them as separate rows.
    #                   'esm'     = [mean(ESM)]
    scorer_drug: str = "pharm"
    scorer_protein: str = "esm"

    # ---- recursive compression -------------------------------------------- #
    # THE ABLATION LADDER. Three rungs, each a strict superset of the last:
    #
    #   compress_enabled=False
    #       No selection. Every unit and segment reaches cross-attention.
    #       This is the accuracy ceiling and the efficiency floor.
    #
    #   compress_enabled=True, rounds=1, retention='fixed', recompress='none'
    #       Single-shot hard top-k at a hand-set ratio. This reproduces the
    #       previous method EXACTLY -- pinned by
    #       tests/test_compression.py::test_single_round_fixed_matches_topk_gather
    #
    #   compress_enabled=True, rounds>1, retention='learned', recompress='context'
    #       The proposed method. Retention is a learned threshold, so the keep
    #       rate is an OUTPUT of training rather than an asserted constant.
    #
    # Any claim about how much each modality should compress must come from the
    # third rung's MEASURED keep rates, never from keep_drug / keep_protein.
    compress_enabled: bool = True
    compress_rounds: int = 2
    compress_retention: str = "learned"   # fixed | learned
    compress_recompress: str = "context"  # none | context | attn
    compress_budget_weight: float = 0.05
    # FIXED 2026-09-08 (was: "target_keep IS NOT A RETENTION TARGET"). The
    # penalty used to be (soft_keep - target_keep).clamp(min=0)**2 where
    # soft_keep was the mean gate value among the KEPT tokens ONLY. Kept
    # implies gate > 0.5 by construction, so soft_keep was bounded below by 0.5
    # and only REACHED 0.5 in the limit where the survivors sit exactly on the
    # threshold -- that is, under maximal pruning. Measured, one round, 60
    # tokens, under the OLD formula:
    #
    #     retention   0.952   0.700   0.484   0.297   0.109   0.026   0.017
    #     soft_keep   0.819   0.716   0.675   0.642   0.623   0.591   0.500
    #     penalty     0.102   0.047   0.031   0.020   0.015   0.008   0.000
    #
    # i.e. the penalty decreased monotonically in retention with no stationary
    # point at 0.50 or anywhere else -- a pure prune-harder pressure regardless
    # of target_keep's value, opposed only by the task gradient. Any
    # target_keep <= 0.5 gave the same qualitative behaviour, which is why
    # sweeping it did not trace a Pareto front.
    #
    # `pharmunit/compression.py` now scores the penalty against the realised
    # keep rate over EVERY valid token (survivors and pruned alike), which can
    # fall anywhere in (0, 1) and reaches the target well before maximal
    # pruning. target_keep is now a real (one-sided) budget ceiling: retention
    # at or under this fraction costs nothing; retention above it is penalised,
    # scaled by compress_budget_weight as before. Regression test:
    # tests/test_compression.py::test_penalty_has_a_real_ceiling.
    #
    # CONSEQUENCE FOR EXISTING RESULTS: every 'learned'-retention run recorded
    # before this fix -- including the efficiency figure in
    # paper/manuscript_draft.md Sec. 4.5 (~19.5% drug / ~2.2% protein
    # retention) -- converged under the OLD, effectively target-independent
    # pressure. Those numbers remain valid measurements of that configuration,
    # but must not be described as "what a 0.50 budget produces": target_keep
    # was not functioning as a budget when they were produced. A fresh run
    # under the corrected formula is needed before that figure is reported
    # against this target in any submitted text. 'fixed'-retention runs are
    # unaffected -- that arm never reads target_keep.
    compress_target_keep: float = 0.50
    compress_temperature: float = 1.0
    compress_min_tokens: int = 1

    # Initial retention for the LEARNED arm. DELIBERATELY separate from
    # keep_drug / keep_protein, which belong to the fixed arm.
    #
    # COLLAPSING THE TWO IS A TRAP. Setting keep_drug = keep_protein = 1.0 to
    # mean "start at full retention and let recursion prune" also sets the FIXED
    # arm's k = ceil(n_valid * 1.0) = n_valid, which silently turns single-shot
    # into the no-compression baseline and deletes the control the
    # non-inferiority result is measured against.
    #
    # WHY 0.95 AND NOT 1.0. The straight-through gate is sigmoid((z - tau)/T);
    # as tau -> -inf every gate saturates at 1 and sigma'(.) -> 0. Measured mean
    # |grad| into the round-0 scorer (rounds=2, recompress='context'):
    #
    #     init_keep      0.50     0.70     0.85     0.95     0.99
    #     drug  (T~7)   3.0e-5   3.1e-5   3.6e-5   2.3e-5   6.7e-6
    #     prot  (T~67)  7.5e-6   1.0e-5   1.0e-5   6.6e-6   3.5e-6
    #
    # 0.85 is the gradient optimum; 0.99 costs roughly 5x. Gradient into `tau`
    # itself is flat (0.0073-0.0087) across the whole range, so HOW MUCH to keep
    # learns fine at any initialisation -- only WHAT to keep degrades.
    # config.validate() refuses anything above 0.99.
    #
    # 0.95 is preferred over the 0.85 optimum to de-confound the modality
    # asymmetry: both streams then start at near-identical retention (0.884 drug
    # / 0.905 protein) rather than 0.35 / 0.41, so a difference in CONVERGED
    # compression is learned rather than inherited from where it started. That
    # asymmetry is the paper's main pruning claim, so protecting it is worth
    # ~35% of the scorer gradient. This is an ablation axis: report the value
    # used, and do not treat it as a constant.
    compress_init_keep: float = 0.95

    # FIXED arm only: k = ceil(n_valid * keep_frac), clamped to >= 1. These are
    # the hand-set constants the learned mode exists to replace, and they are
    # NOT evidence about the information density of either modality.
    #
    # NOMINAL IS NOT REALISED. The ceiling rounds up, and the bias scales with
    # 1 / tokens_per_sample, so it is modality-dependent -- measured on Human:
    #     keep_drug    = 0.50, ~6 units/molecule  -> 0.615 kept  (+0.108)
    #     keep_protein = 0.70, ~67 segments       -> 0.709 kept  (+0.009)
    # Comparing these two NOMINAL values is precisely the arithmetic error
    # behind the withdrawn manuscript's "1.7x" claim. Every budget-matched
    # comparison must use the realised rates logged to history.csv.
    keep_drug: float = 0.50
    keep_protein: float = 0.70

    # ---- model
    hidden_dim: int = 256
    n_heads: int = 4
    n_cross_layers: int = 2
    dropout: float = 0.1
    gnn_layers: int = 3

    # ---- optimisation
    batch_size: int = 32
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 12              # early stopping on val AUROC
    num_workers: int = 0

    # ---- experiment
    seed: int = 0
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    device: str = "cuda"
    log_dir: str = "runs"
    tag: str = "full"

    def validate(self) -> None:
        """Fail fast on combinations that would silently produce a wrong number."""
        if self.compress_retention not in {"fixed", "learned"}:
            raise ValueError(f"compress_retention: {self.compress_retention!r}")
        if self.compress_recompress not in {"none", "context", "attn"}:
            raise ValueError(f"compress_recompress: {self.compress_recompress!r}")
        if self.compress_enabled and self.compress_rounds < 1:
            raise ValueError("compress_rounds must be >= 1 when compression is on")
        if self.compress_rounds > 1 and self.compress_recompress == "none":
            raise ValueError(
                "rounds>1 with recompress='none' is a degenerate configuration: "
                "with static scores, nested top-k equals a single top-k at the "
                "product ratio, so the extra rounds change nothing. Set "
                "recompress='context' or 'attn', or use rounds=1.")
        if self.scorer_protein == "pocket" and not self.p2rank_dir:
            raise ValueError(
                "scorer_protein='pocket' with no p2rank_dir: the pocket channel "
                "would be identically zero, making this indistinguishable from "
                "'esm'. Set p2rank_dir, or use scorer_protein='esm'.")
        if not 0.0 < self.compress_init_keep <= 0.99:
            raise ValueError(
                f"compress_init_keep must be in (0, 0.99]; {self.compress_init_keep} "
                f"saturates the gate and starves the scorer of gradient.")
        if self.split_mode not in {"given", "random", "cold_drug", "cold_target", "cold_pair"}:
            raise ValueError(f"split_mode: {self.split_mode!r}")

    def paths(self) -> dict[str, Path]:
        return {k: Path(v) for k, v in {
            "train": self.train_file, "val": self.val_file, "test": self.test_file,
            "esm_cache": self.esm_cache_dir, "log": self.log_dir,
        }.items()}
