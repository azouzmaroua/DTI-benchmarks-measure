# Reproduce the drug–target benchmark audit

This package accompanies *How test population and comparator choice affect
drug–target interaction benchmarks*. It covers Human, *C. elegans*, BioSNAP,
and BindingDB, with five seeded splits for each of four protocols.

## Replay the reported comparisons

The [frozen score archive](dti-frozen-scores-v1.zip) contains 80 model score packs
and 80 aligned reference-fit score packs. Each pack contains saved predictions,
binary labels and hashed row and entity identifiers. The staging command checks
the archive and each pack against the recorded SHA-256 hashes before copying
the inputs into the local evidence directories.

Run these commands from the root of the `codex/reviewer-reproduction` branch.
The score replay uses Python 3.12, NumPy, and pandas on a CPU.

```bash
python -m pip install -r reproduction/requirements.txt
python reproduction/scripts/stage_score_inputs.py reproduction/dti-frozen-scores-v1.zip
python reproduction/scripts/recompute_from_score_pack.py
python reproduction/scripts/recompute_revision_diagnostics.py
python reproduction/scripts/replay_comparator_claims.py
python reproduction/scripts/replay_bindingdb_headlines.py
python reproduction/scripts/replay_cold_target_controls.py
python reproduction/scripts/audit_human_test_exclusion.py
python reproduction/scripts/review_score_diagnostics.py
python reproduction/scripts/replay_bindingdb_strict_l2_partition.py
```

| Check | Expected result |
| --- | --- |
| Score replay | 80 pack hashes, 120 cold-target endpoint records, and 48 pooled CPU-model means and margins |
| Reference replacement | Six of 36 primary mean margins reverse. Five survive every single-split omission. The expanded historical analysis has ten reversals in 60 cells. |
| BindingDB cold-target headline results | The strict L2 mean pooled AUROC goes from 0.8003 on all test rows to 0.5350 on eligible rows. Twenty-four of 25 model–split margins go from negative to positive. The LR minus DrugBAN mean margin goes from −0.0241 on eligible rows to +0.0255 for pair-weighted within-drug AUROC. |
| Strict L2 sensitivity | The historical and strict score vectors align on all 80 splits. Refitting changes eight validation choices. The primary reversals are the same. |
| Cold-target controls and support | 40 L0/L1 split records and aggregate support from 3,564 eligible-drug records across 20 splits |
| Human sensitivity | 43 CSV-only negative pairs. Removing their flagged test rows leaves eligible pooled and within-drug AUROC unchanged. |
| BindingDB resampling and BioSNAP score ranks | Regenerates `review_score_diagnostics.json` |
| BindingDB eligibility partition | Strict L2 averages 0.8003 full pooled and 0.5350 eligible pooled. Across-drug comparisons between two ineligible drugs contribute 73.64% of its full pooled AUROC above 0.5. |

The two JSON-generating scripts write to `reproduction/replay-output/`.
Their frozen counterparts are under `reproduction/evidence/`. Compare the
numeric results, since the recorded NumPy version may differ. The Human
exclusion check also reads the existing Human CSV and TXT files in the checkout.

The BindingDB headline results and the 36 primary comparator margins can be
recalculated from per-pair scores. The expanded comparator analysis has complete
per-pair scores for 55 of 60 cells. The other five use archived mean AUROCs,
with the number of available split score vectors recorded per cell in
[`sign_stability_cells.csv`](evidence/sign_stability_cells.csv).

## Reconstruct L0 and refit L2

Use a separate Python 3.13 environment. The archived fits used Python 3.13.7.
The frozen splitter and reference source are in `refit_workspace/`. The exact
benchmark CSV filenames and hashes are recorded in
[`packaged_input_manifest.json`](evidence/packaged_input_manifest.json).
The programs default to reading the checkout's `datasets/` directory. Use
`--inputs-root` to point either program at a different directory containing the
same `datasets/` layout. Both programs check the reconstructed fold hashes.

```bash
python -m pip install -r reproduction/requirements-refit.txt
python reproduction/scripts/reproduce_L0.py
python reproduction/refit_workspace/analysis_v38/l2_refit_2026-11-07/run_l2.py --jobs 4 --out reproduction/replay-output/l2-refit
```

The L0 check should reproduce 80 split identities and validation/test AUROCs.
The L2 program checks the ordered test rows, refits the historical and strict
controls, and writes aligned scores and a run audit to a new output directory.
Compare with [`evidence/refits/`](evidence/refits/). Use `--jobs 1` to run the
refits sequentially or `--datasets human` for a smaller run.

## Evidence inventory

- [`score_pack_manifest.json`](evidence/score_pack_manifest.json) records
  prediction coverage and SHA-256 hashes for the 80 per-split score packs.
- [`identity_ladder.json`](evidence/identity_ladder.json) records fold sizes,
  split fingerprints, validation selections, and reference AUROCs.
- [`archive_provenance.json`](evidence/archive_provenance.json) identifies the
  frozen source archive and records hashes for the 80 retained L2 refit packs.
- [`evidence/`](evidence/) also contains the fold audit, result tables used in
  replay assertions, and the saved Human exclusion and BindingDB diagnostics.
  The 359 archived prediction vectors include 240 CPU runs, 80 DrugBAN runs,
  and 39 MolTrans runs. External summary-only results remain labelled as such.

The author-supplied score packs contain binary labels, fixed predictions, and
hashed entity and row identifiers. The existing benchmark inputs retain their
source terms.
Model retraining and embedding regeneration require the original model
environments and embedding extraction information. The package includes the
records needed for evaluation without model checkpoints or embedding caches.
