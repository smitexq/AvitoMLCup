#!/usr/bin/env python3
"""Memory-conscious audit for the Avito recommendation ranking competition.

Reads Parquet files in batches and inspects embedding metadata without loading
embedding memmaps into RAM. Run against the directory containing train/, val/,
test/ and sample_submission.parquet.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with: python -m pip install numpy pyarrow\n"
        f"Original import error: {exc}"
    )

SPLITS = ("train", "val", "test")
BASE_COLUMNS = [
    "feed_id",
    "timestamp",
    "item_id",
    "target",
    "pos",
    "category_id",
    "item_id__embedding_idx",
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]


def first_present(row: dict[str, Any], key: str) -> list[Any]:
    value = row.get(key)
    return value if isinstance(value, list) else []


def update_index_stats(values: list[Any], stats: dict[str, Any], upper_bound: int | None = None) -> None:
    for value in values:
        if value is None:
            stats["null"] += 1
            continue
        value = int(value)
        stats["total"] += 1
        if value == -1:
            stats["missing_minus_one"] += 1
        elif value < -1:
            stats["invalid_negative"] += 1
        else:
            stats["valid_nonnegative"] += 1
            if upper_bound is not None and value >= upper_bound:
                stats["out_of_bounds"] += 1
            if stats["max_index"] is None or value > stats["max_index"]:
                stats["max_index"] = value


def load_embedding_meta(split_dir: Path) -> dict[str, Any] | None:
    meta_path = split_dir / "item_embeddings" / "data.meta"
    memmap_path = split_dir / "item_embeddings" / "data.memmap"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        result: dict[str, Any] = {"meta": meta, "meta_path_exists": True,
                                  "memmap_path_exists": memmap_path.exists()}
        if "shape" in meta and "dtype" in meta:
            shape = tuple(int(x) for x in meta["shape"])
            dtype = np.dtype(meta["dtype"])
            expected_bytes = math.prod(shape) * dtype.itemsize
            actual_bytes = memmap_path.stat().st_size if memmap_path.exists() else None
            result.update({
                "shape": list(shape),
                "dtype": str(dtype),
                "order": meta.get("order"),
                "expected_bytes": expected_bytes,
                "actual_bytes": actual_bytes,
                "file_size_matches_metadata": actual_bytes == expected_bytes if actual_bytes is not None else False,
            })
        return result
    except Exception as exc:
        return {"error": f"Could not read embedding metadata: {exc}"}


def audit_split(root: Path, split: str, batch_size: int) -> dict[str, Any]:
    split_dir = root / split
    impressions_dir = split_dir / "impressions"
    files = sorted(impressions_dir.glob("part-*.parquet"))
    if not files:
        return {"split": split, "error": f"No part-*.parquet files found in {impressions_dir}"}

    first_pf = pq.ParquetFile(files[0])
    available = set(first_pf.schema_arrow.names)
    embedding_info = load_embedding_meta(split_dir)
    embedding_rows = None
    if embedding_info and "shape" in embedding_info and embedding_info["shape"]:
        embedding_rows = int(embedding_info["shape"][0])
    columns = [c for c in BASE_COLUMNS if c in available]

    result: dict[str, Any] = {
        "split": split,
        "parquet_files": len(files),
        "columns_in_first_file": sorted(available),
        "feeds": 0,
        "candidates": 0,
        "target_positive": 0,
        "target_negative": 0,
        "target_missing_or_unavailable": 0,
        "feeds_with_positive": 0,
        "feeds_without_positive_or_unknown": 0,
        "candidate_count_min": None,
        "candidate_count_max": 0,
        "candidate_count_sum": 0,
        "candidate_count_distribution": {},
        "history_event_count_sum": 0,
        "history_event_count_max": 0,
        "history_count_distribution": {},
        "timestamp_min": None,
        "timestamp_max": None,
        "pos_column_present": "pos" in available,
        "pos_values_total": 0,
        "pos_null_values": 0,
        "candidate_embedding_indices": {
            "total": 0, "missing_minus_one": 0, "valid_nonnegative": 0,
            "invalid_negative": 0, "null": 0, "max_index": None, "out_of_bounds": 0,
        },
        "history_embedding_indices": {
            "total": 0, "missing_minus_one": 0, "valid_nonnegative": 0,
            "invalid_negative": 0, "null": 0, "max_index": None, "out_of_bounds": 0,
        },
        "candidate_category_frequency": {},
        "history_event_type_frequency": {},
        "history_event_source_frequency": {},
    }

    candidate_lengths: Counter[int] = Counter()
    history_lengths: Counter[int] = Counter()
    categories: Counter[str] = Counter()
    event_types: Counter[str] = Counter()
    event_sources: Counter[str] = Counter()

    for file_path in files:
        pf = pq.ParquetFile(file_path)
        file_cols = set(pf.schema_arrow.names)
        cols_for_file = [c for c in columns if c in file_cols]
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols_for_file):
            rows = batch.to_pylist()
            for row in rows:
                result["feeds"] += 1
                ts = row.get("timestamp")
                if ts is not None:
                    ts = int(ts)
                    result["timestamp_min"] = ts if result["timestamp_min"] is None else min(result["timestamp_min"], ts)
                    result["timestamp_max"] = ts if result["timestamp_max"] is None else max(result["timestamp_max"], ts)

                item_ids = first_present(row, "item_id")
                n_candidates = len(item_ids)
                result["candidates"] += n_candidates
                result["candidate_count_sum"] += n_candidates
                result["candidate_count_min"] = n_candidates if result["candidate_count_min"] is None else min(result["candidate_count_min"], n_candidates)
                result["candidate_count_max"] = max(result["candidate_count_max"], n_candidates)
                candidate_lengths[n_candidates] += 1

                target = row.get("target")
                if isinstance(target, list):
                    positives = sum(1 for x in target if x == 1)
                    negatives = sum(1 for x in target if x == 0)
                    result["target_positive"] += positives
                    result["target_negative"] += negatives
                    result["target_missing_or_unavailable"] += sum(1 for x in target if x is None)
                    if positives > 0:
                        result["feeds_with_positive"] += 1
                    else:
                        result["feeds_without_positive_or_unknown"] += 1
                else:
                    result["target_missing_or_unavailable"] += n_candidates
                    result["feeds_without_positive_or_unknown"] += 1

                pos = row.get("pos")
                if isinstance(pos, list):
                    result["pos_values_total"] += len(pos)
                    result["pos_null_values"] += sum(1 for x in pos if x is None)

                update_index_stats(first_present(row, "item_id__embedding_idx"), result["candidate_embedding_indices"], embedding_rows)
                update_index_stats(first_present(row, "history__item_id__embedding_idx"), result["history_embedding_indices"], embedding_rows)

                hist_items = first_present(row, "history__item_id")
                h = len(hist_items)
                result["history_event_count_sum"] += h
                result["history_event_count_max"] = max(result["history_event_count_max"], h)
                history_lengths[h] += 1

                for value in first_present(row, "category_id"):
                    categories[str(value)] += 1
                for value in first_present(row, "history__event_type"):
                    event_types[str(value)] += 1
                for value in first_present(row, "history__event_source"):
                    event_sources[str(value)] += 1

    result["candidate_count_distribution"] = {str(k): v for k, v in sorted(candidate_lengths.items())}
    result["history_count_distribution"] = {str(k): v for k, v in sorted(history_lengths.items())}
    result["candidate_category_frequency"] = dict(categories.most_common())
    result["history_event_type_frequency"] = dict(event_types.most_common())
    result["history_event_source_frequency"] = dict(event_sources.most_common())
    result["target_known_total"] = result["target_positive"] + result["target_negative"]
    result["positive_rate"] = (
        result["target_positive"] / result["target_known_total"]
        if result["target_known_total"] else None
    )
    result["average_candidates_per_feed"] = (
        result["candidates"] / result["feeds"] if result["feeds"] else None
    )
    result["average_history_events_per_feed"] = (
        result["history_event_count_sum"] / result["feeds"] if result["feeds"] else None
    )

    result["embedding_table"] = embedding_info
    return result


def audit_submission(root: Path, batch_size: int) -> dict[str, Any] | None:
    candidates = [root / "sample_submission.parquet", root / "test" / "sample_submission.parquet"]
    candidates += [p for p in root.rglob("sample_submission.parquet") if p not in candidates]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None
    pf = pq.ParquetFile(path)
    cols = set(pf.schema_arrow.names)
    report: dict[str, Any] = {"path": str(path), "rows": pf.metadata.num_rows, "columns": sorted(cols)}
    expected = {"feed_id", "item_id", "score"}
    report["has_expected_columns"] = expected.issubset(cols)
    if "score" in cols:
        nulls = 0
        nan_count = 0
        inf_count = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=["score"]):
            arr = batch.column(0).to_numpy(zero_copy_only=False)
            nulls += int(batch.column(0).null_count)
            try:
                vals = np.asarray(arr, dtype=np.float64)
                nan_count += int(np.isnan(vals).sum())
                inf_count += int(np.isinf(vals).sum())
            except (TypeError, ValueError):
                pass
        report.update({"score_nulls": nulls, "score_nans": nan_count, "score_infinities": inf_count})
    return report


def fmt_timestamp(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def print_report(report: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("AVITO DATASET AUDIT")
    print("=" * 72)
    for split in SPLITS:
        s = report.get(split, {})
        print(f"\n[{split.upper()}]")
        if "error" in s:
            print("  ERROR:", s["error"])
            continue
        print(f"  Parquet files:             {s['parquet_files']:,}")
        print(f"  Feeds:                     {s['feeds']:,}")
        print(f"  Candidates:                {s['candidates']:,}")
        print(f"  Candidates/feed:           {s['average_candidates_per_feed']:.2f}" if s['average_candidates_per_feed'] is not None else "  Candidates/feed:           n/a")
        print(f"  Candidate count min/max:   {s['candidate_count_min']} / {s['candidate_count_max']}")
        if s["target_known_total"]:
            print(f"  Target 1 / target 0:       {s['target_positive']:,} / {s['target_negative']:,}")
            print(f"  Positive rate:             {s['positive_rate']:.4%}")
            print(f"  Feeds with positive:       {s['feeds_with_positive']:,}")
        else:
            print("  Target:                    not available")
        print(f"  History events/feed:       {s['average_history_events_per_feed']:.2f}" if s['average_history_events_per_feed'] is not None else "  History events/feed:       n/a")
        print(f"  History length max:        {s['history_event_count_max']}")
        print(f"  Timestamp UTC:             {fmt_timestamp(s['timestamp_min'])} .. {fmt_timestamp(s['timestamp_max'])}")
        for label, key in (("Candidate embeddings", "candidate_embedding_indices"), ("History embeddings", "history_embedding_indices")):
            e = s[key]
            if e["total"]:
                missing_pct = e["missing_minus_one"] / e["total"] * 100
                print(f"  {label}:       {e['total']:,} indices; -1 missing: {e['missing_minus_one']:,} ({missing_pct:.2f}%); out of bounds: {e['out_of_bounds']:,}; max: {e['max_index']}")
        emb = s.get("embedding_table")
        if emb:
            if "shape" in emb:
                print(f"  Embedding matrix:          shape={emb['shape']}, dtype={emb['dtype']}, bytes_match={emb['file_size_matches_metadata']}")
            elif "error" in emb:
                print(f"  Embedding metadata error:  {emb['error']}")
    sub = report.get("sample_submission")
    if sub:
        print("\n[SAMPLE SUBMISSION]")
        print(f"  Path:                      {sub['path']}")
        print(f"  Rows:                      {sub['rows']:,}")
        print(f"  Expected columns present:  {sub['has_expected_columns']}")
        if "score_nulls" in sub:
            print(f"  Score null / NaN / Inf:    {sub['score_nulls']} / {sub['score_nans']} / {sub['score_infinities']}")
    print("\nFull report saved to audit_report.json")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Avito ranking competition data with low memory usage")
    parser.add_argument("--data", required=True, help="Path to competition root containing train/, val/, test/")
    parser.add_argument("--batch-size", type=int, default=128, help="Parquet rows per batch (default: 128)")
    args = parser.parse_args()

    root = Path(args.data).expanduser().resolve()
    if not root.exists():
        print(f"Data directory does not exist: {root}", file=sys.stderr)
        return 2
    if args.batch_size < 1:
        print("--batch-size must be >= 1", file=sys.stderr)
        return 2

    report: dict[str, Any] = {"data_root": str(root), "batch_size": args.batch_size}
    for split in SPLITS:
        report[split] = audit_split(root, split, args.batch_size)
    report["sample_submission"] = audit_submission(root, args.batch_size)

    out = root / "audit_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nJSON report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
