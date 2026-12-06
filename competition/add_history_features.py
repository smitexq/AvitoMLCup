from pathlib import Path
import math
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")
PREPARED = ROOT / "prepared"

TRAIN_BASE = PREPARED / "train_sample_50k.parquet"
VAL_BASE = PREPARED / "val_features.parquet"

TRAIN_SOURCE = ROOT / "train"
VAL_SOURCE = ROOT / "val"

TRAIN_OUTPUT = PREPARED / "train_history_features_50k.parquet"
VAL_OUTPUT = PREPARED / "val_history_features.parquet"

BATCH_SIZE = 64
FLUSH_FEEDS = 500
DECAY_TAU = 50.0

SOURCE_COLUMNS = ["feed_id", "category_id", "history__category_id"]

FEATURE_NAMES = [
    "hist_cat_10",
    "hist_cat_100",
    "hist_cat_share_256",
    "hist_cat_last_pos",
    "hist_cat_decay",
    "hist_cat_recent",
]


def selected_feed_ids(base_path):
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    ids = pd.read_parquet(base_path, columns=["feed_id"])["feed_id"].unique()
    return set(map(int, ids))


def make_one_feed_features(row):
    categories = row["category_id"] or []
    history = row["history__category_id"] or []

    # History is ordered newest -> oldest. Ignore null and negative categories.
    history = history[:256]
    stats = {}
    valid_history_count = 0

    for pos, value in enumerate(history):
        if value is None:
            continue
        category = int(value)
        if category < 0:
            continue

        valid_history_count += 1
        entry = stats.get(category)
        if entry is None:
            # count10, count100, count256, decay_sum, first_position
            entry = [0, 0, 0, 0.0, pos]
            stats[category] = entry

        entry[2] += 1
        if pos < 100:
            entry[1] += 1
        if pos < 10:
            entry[0] += 1
        entry[3] += math.exp(-pos / DECAY_TAU)

    n = len(categories)
    out = {
        "hist_cat_10": np.zeros(n, dtype=np.float32),
        "hist_cat_100": np.zeros(n, dtype=np.float32),
        "hist_cat_share_256": np.zeros(n, dtype=np.float32),
        "hist_cat_last_pos": np.full(n, 257, dtype=np.float32),
        "hist_cat_decay": np.zeros(n, dtype=np.float32),
        "hist_cat_recent": np.zeros(n, dtype=np.float32),
    }

    for i, value in enumerate(categories):
        if value is None:
            continue
        category = int(value)
        if category < 0:
            continue
        entry = stats.get(category)
        if entry is None:
            continue

        out["hist_cat_10"][i] = entry[0]
        out["hist_cat_100"][i] = entry[1]
        out["hist_cat_share_256"][i] = (
            entry[2] / valid_history_count if valid_history_count else 0.0
        )
        out["hist_cat_last_pos"][i] = entry[4]
        out["hist_cat_decay"][i] = entry[3]
        out["hist_cat_recent"][i] = 1.0 if entry[0] > 0 else 0.0

    return out


def process_split(split_name, source_root, base_path, output_path):
    wanted_ids = selected_feed_ids(base_path)
    print(f"\n{split_name}: feeds requested = {len(wanted_ids):,}")

    files = sorted(source_root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {source_root}")
    print(f"{split_name}: parquet files = {len(files)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    writer = None
    buffer = {name: [] for name in ["feed_id", "candidate_idx", *FEATURE_NAMES]}
    found_ids = set()
    processed_feeds = 0
    processed_candidates = 0
    started = time.time()

    def flush():
        nonlocal writer, buffer
        if not buffer["feed_id"]:
            return
        table = pa.table({
            "feed_id": pa.array(np.concatenate(buffer["feed_id"]), type=pa.int64()),
            "candidate_idx": pa.array(np.concatenate(buffer["candidate_idx"]), type=pa.int32()),
            **{
                name: pa.array(np.concatenate(buffer[name]), type=pa.float32())
                for name in FEATURE_NAMES
            },
        })
        if writer is None:
            writer = pq.ParquetWriter(output_path, table.schema, compression="zstd")
        writer.write_table(table)
        buffer = {name: [] for name in ["feed_id", "candidate_idx", *FEATURE_NAMES]}

    for file_idx, path in enumerate(files, start=1):
        pf = pq.ParquetFile(path)
        available = set(pf.schema_arrow.names)
        missing = set(SOURCE_COLUMNS) - available
        if missing:
            raise ValueError(f"{path} lacks required columns: {sorted(missing)}")

        for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=SOURCE_COLUMNS):
            for row in batch.to_pylist():
                feed_id = int(row["feed_id"])
                if feed_id not in wanted_ids or feed_id in found_ids:
                    continue

                categories = row["category_id"] or []
                feats = make_one_feed_features(row)
                n = len(categories)

                buffer["feed_id"].append(np.full(n, feed_id, dtype=np.int64))
                buffer["candidate_idx"].append(np.arange(n, dtype=np.int32))
                for name in FEATURE_NAMES:
                    buffer[name].append(feats[name])

                found_ids.add(feed_id)
                processed_feeds += 1
                processed_candidates += n

                if processed_feeds % FLUSH_FEEDS == 0:
                    flush()
                    elapsed = (time.time() - started) / 60
                    print(
                        f"{split_name}: feeds {processed_feeds:,}/{len(wanted_ids):,}, "
                        f"candidates {processed_candidates:,}, {elapsed:.1f} min",
                        flush=True,
                    )

        print(f"{split_name}: scanned {file_idx}/{len(files)} files", flush=True)
        if len(found_ids) == len(wanted_ids):
            break

    flush()
    if writer is not None:
        writer.close()

    missing_ids = wanted_ids - found_ids
    if missing_ids:
        sample = list(missing_ids)[:10]
        raise RuntimeError(
            f"{split_name}: found {len(found_ids):,}/{len(wanted_ids):,} feeds; "
            f"missing examples: {sample}"
        )

    print(f"{split_name}: saved {output_path}")
    print(f"{split_name}: feeds={processed_feeds:,}, candidates={processed_candidates:,}")
    print(f"{split_name}: elapsed={(time.time() - started) / 60:.2f} min")


def main():
    process_split(
        "TRAIN",
        TRAIN_SOURCE,
        TRAIN_BASE,
        TRAIN_OUTPUT,
    )
    process_split(
        "VALIDATION",
        VAL_SOURCE,
        VAL_BASE,
        VAL_OUTPUT,
    )


if __name__ == "__main__":
    main()
