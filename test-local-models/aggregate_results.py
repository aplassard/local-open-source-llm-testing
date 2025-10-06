#!/usr/bin/env python3
"""Aggregate JSON evaluation results into a single CSV sheet."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine JSON evaluation outputs under results/ into a CSV file."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="results",
        help="Directory containing JSON result files (default: results)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="results/combined_results.csv",
        help="Path for the generated CSV (default: results/combined_results.csv)",
    )
    return parser.parse_args(argv)


def discover_json_files(results_dir: Path) -> List[Path]:
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    return sorted(
        path for path in results_dir.iterdir() if path.suffix.lower() == ".json"
    )


def flatten_record(record: Dict) -> Dict:
    flat = dict(record)
    extra = flat.pop("extra", {}) or {}
    for key, value in extra.items():
        flat[f"extra_{key}"] = value
    return flat


def iter_records(json_files: Iterable[Path]) -> Iterable[Dict]:
    for path in json_files:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, list):
            raise ValueError(f"Expected list in {path}, got {type(payload).__name__}")
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Expected object entries in {path}, got {type(item).__name__}"
                )
            flat = flatten_record(item)
            flat["source_file"] = path.name
            handle = flat.get("model_handle", "") or ""
            if isinstance(handle, str) and ":" in handle:
                variant = handle.split(":")[-1]
                flat["model_variant"] = variant
                flat["quant_family"] = variant.split("_")[0]
            yield flat


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    results_dir = Path(args.results_dir).resolve()
    output_path = Path(args.output)
    json_files = discover_json_files(results_dir)

    rows = list(iter_records(json_files))
    if not rows:
        print("No result records found", file=sys.stderr)
        return 1

    fieldnames = sorted({key for row in rows for key in row.keys()})
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
