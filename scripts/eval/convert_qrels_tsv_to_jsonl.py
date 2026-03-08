#!/usr/bin/env python3
"""Convert qrels TSV files to relevance.jsonl format.

This script converts qrels in TSV format (query_id, doc_id, relevance) to the
JSONL format expected by evaluate_model.py.

Input TSV format (with header):
    query_id    doc_id    relevance
    q1          d1        1

Output JSONL format:
    {"query-id": "q1", "corpus-id": "d1", "score": 1}

Usage:
    python convert_qrels_tsv_to_jsonl.py --data-dir /path/to/data --datasets dataset1 dataset2
"""

import argparse
import json
from pathlib import Path


def convert_tsv_to_jsonl(tsv_path: Path, output_path: Path) -> int:
    """Convert a TSV qrels file to JSONL format.

    Args:
        tsv_path: Path to input TSV file
        output_path: Path to output JSONL file

    Returns:
        Number of relevance judgments converted
    """
    count = 0
    with open(tsv_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:
        # Skip header
        header = f_in.readline().strip()
        if not header:
            return 0

        for line in f_in:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                query_id, doc_id, relevance = parts[0], parts[1], parts[2]
                record = {
                    "query-id": query_id,
                    "corpus-id": doc_id,
                    "score": int(relevance)
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(
        description="Convert qrels TSV files to relevance.jsonl format"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Base directory containing dataset folders"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset names to convert"
    )
    parser.add_argument(
        "--qrels-file",
        type=str,
        default="qrels_test.tsv",
        help="Name of the qrels TSV file (default: qrels_test.tsv)"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="relevance.jsonl",
        help="Name of the output JSONL file (default: relevance.jsonl)"
    )

    args = parser.parse_args()

    for dataset in args.datasets:
        dataset_dir = args.data_dir / dataset
        tsv_path = dataset_dir / args.qrels_file
        output_path = dataset_dir / args.output_file

        if not tsv_path.exists():
            print(f"Warning: {tsv_path} not found, skipping {dataset}")
            continue

        count = convert_tsv_to_jsonl(tsv_path, output_path)
        print(f"Converted {dataset}: {count} relevance judgments -> {output_path}")


if __name__ == "__main__":
    main()
