"""Compare the retained Human TXT and CSV pools using only the standard library.

Run with Python -I -B. Use --check to reproduce the saved JSON without writing.
No project modules are imported; only the requested audit JSON is written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


REPORT = Path("paper/jbi_submission_2026-11-01/audit/input_variant_comparison.json")
FOLDS = ("train", "val", "test")


def label_counts(labels):
    counts = Counter(labels)
    return {str(label): counts[label] for label in (0, 1)}


def fingerprint(root, path, content):
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "absolute_path": str(path),
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def load_input(root, relative_path):
    path = root / relative_path
    content = path.read_bytes()
    rows, skipped = [], 0
    if path.suffix == ".txt":
        # Mirror pharmunit.dataset.load_pair_txt: first two fields and last label.
        for line in io.StringIO(content.decode("utf-8", errors="ignore")):
            fields = line.strip().split()
            if len(fields) < 3:
                skipped += 1
                continue
            try:
                label = int(fields[-1])
            except ValueError:
                skipped += 1
                continue
            rows.append((fields[0], fields[1], label))
    else:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        columns = {name.lower(): name for name in reader.fieldnames or []}
        for row in reader:
            value = Decimal(row[columns["y"]])
            if value not in (0, 1):
                raise ValueError(f"Nonbinary label in {path}, record {reader.line_num}")
            rows.append((row[columns["smiles"]], row[columns["protein"]], int(value)))
    if any(label not in (0, 1) for _, _, label in rows):
        raise ValueError(f"Nonbinary labels in {path}")
    record = fingerprint(root, path, content)
    record.update(
        parsed_rows=len(rows),
        unique_pairs=len({(drug, target) for drug, target, _ in rows}),
        row_label_counts=label_counts(label for _, _, label in rows),
        skipped_lines=skipped,
    )
    return rows, record


def pool_summary(rows):
    labels_by_pair = defaultdict(set)
    for drug, target, label in rows:
        labels_by_pair[drug, target].add(label)
    contradictory = {pair for pair, labels in labels_by_pair.items() if len(labels) > 1}
    contradictory_rows = sum((drug, target) in contradictory for drug, target, _ in rows)
    # Mirror clean_pairs: discard all contradictory rows, then deduplicate pairs.
    clean = {
        pair: next(iter(labels))
        for pair, labels in labels_by_pair.items()
        if pair not in contradictory
    }
    return clean, {
        "parsed_rows": len(rows),
        "row_label_counts": label_counts(label for _, _, label in rows),
        "unique_pairs_before_cleaning": len(labels_by_pair),
        "contradictory_pairs_removed": len(contradictory),
        "contradictory_rows_removed": contradictory_rows,
        "duplicate_rows_removed_after_contradictions": len(rows) - contradictory_rows - len(clean),
        "cleaned_pairs": len(clean),
        "cleaned_pair_label_counts": label_counts(clean.values()),
        "cleaned_drugs": len({drug for drug, _ in clean}),
        "cleaned_targets": len({target for _, target in clean}),
    }


def build_report(root):
    variants, pools = {}, {}
    for variant, paths in {
        "raw_txt": [Path(f"data_raw/Human_{fold}.txt") for fold in FOLDS],
        "current_csv": [Path(f"datasets/human/random/{fold}.csv") for fold in FOLDS],
    }.items():
        pooled_rows, files = [], []
        for relative_path in paths:
            rows, record = load_input(root, relative_path)
            pooled_rows.extend(rows)
            files.append(record)
        pools[variant], summary = pool_summary(pooled_rows)
        variants[variant] = {"inputs": files, "pooled": summary}

    raw, current = pools["raw_txt"], pools["current_csv"]
    shared = raw.keys() & current.keys()
    csv_only, raw_only = current.keys() - raw.keys(), raw.keys() - current.keys()
    agreements = sum(raw[pair] == current[pair] for pair in shared)
    comparison = {
        "shared_pairs": len(shared),
        "shared_label_agreements": agreements,
        "shared_label_disagreements": len(shared) - agreements,
        "shared_agreement_label_counts": label_counts(raw[p] for p in shared if raw[p] == current[p]),
        "csv_only_pairs": len(csv_only),
        "csv_only_label_counts": label_counts(current[pair] for pair in csv_only),
        "raw_txt_only_pairs": len(raw_only),
        "raw_txt_only_label_counts": label_counts(raw[pair] for pair in raw_only),
    }
    source_anchors = []
    for relative_path, functions in (
        ("pharmunit/dataset.py", {"load_pair_csv": 23, "load_pair_txt": 53}),
        ("pharmunit/data.py", {"clean_pairs": 59}),
    ):
        path = root / relative_path
        record = fingerprint(root, path, path.read_bytes())
        record["function_start_lines"] = functions
        source_anchors.append(record)
    script = Path(__file__).resolve()
    return {
        "schema_version": 1,
        "dataset": "human",
        "workspace_root": str(root),
        "method": {
            "pooling": "Concatenate train, val and test within each input variant.",
            "pair_identity": "Exact supplied SMILES and protein-sequence strings; no canonicalisation.",
            "cleaning": "Remove every row for contradictory-label pairs, then deduplicate exact pairs.",
            "label_semantics": "Supplied binary labels: 0 is negative, 1 is positive.",
            "comparison_unit": "Unique pairs after cleaning, not original rows or fold membership.",
            "implementation": "Independent Python standard-library reproduction; no project imports.",
            "source_anchors": source_anchors,
        },
        "variants": variants,
        "comparison": comparison,
        "interpretation_limit": "File comparison does not establish the upstream origin or generation of CSV-only pairs.",
        "reproduction_script": fingerprint(root, script, script.read_bytes()),
        "reproduction_command": "python -I -B paper/jbi_submission_2026-11-01/reproduction/audit_input_variants.py --check",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Compare with the saved JSON; write nothing.")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / REPORT
    report = build_report(root)
    if args.check:
        saved = json.loads(output.read_text(encoding="utf-8"))
        if saved != report:
            raise SystemExit("FAIL: saved audit differs from the recomputed audit")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "verified" if args.check else "saved", "output": str(output), **report["comparison"]}))


if __name__ == "__main__":
    main()
