
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# =========================
# SETTINGS
# =========================

ROOT = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition"
)

PREPARED = ROOT / "prepared"

BATCH_SIZE = 32


# =========================
# EMBEDDINGS
# =========================

def open_embeddings(split):
    folder = ROOT / split / "item_embeddings"

    meta = json.loads(
        (folder / "data.meta").read_text(encoding="utf-8")
    )

    shape = tuple(meta["shape"])
    dtype = np.dtype(meta["dtype"])

    embeddings = np.memmap(
        folder / "data.memmap",
        dtype=dtype,
        mode="r",
        shape=shape,
        order=meta["order"]
    )

    print(
        f"{split}: embeddings {shape}, dtype={dtype}"
    )

    return embeddings


# =========================
# COSINE SIMILARITY
# =========================

def calculate_cosine(user_embedding, item_indices, item_table):
    """
    Возвращает:
      cosine similarity;
      индикатор отсутствующего embedding.

    Индекс -1 означает отсутствие embedding.
    """

    indices = np.asarray(
        item_indices,
        dtype=np.int64
    )

    n = len(indices)

    cosine = np.zeros(n, dtype=np.float32)
    missing = (indices < 0).astype(np.int8)

    valid = indices >= 0

    if not np.any(valid):
        return cosine, missing

    user = np.asarray(
        user_embedding,
        dtype=np.float32
    )

    user_norm = np.linalg.norm(user)

    if user_norm == 0:
        missing[:] = 1
        return cosine, missing

    valid_indices = indices[valid]

    if valid_indices.max() >= item_table.shape[0]:
        raise IndexError("Embedding index exceeds table size")

    # Читаем только нужные векторы из memmap.
    item_vectors = np.asarray(
        item_table[valid_indices],
        dtype=np.float32
    )

    dots = item_vectors @ user

    item_norms = np.linalg.norm(
        item_vectors,
        axis=1
    )

    denominators = user_norm * item_norms

    valid_norms = denominators > 0

    values = np.zeros(
        len(valid_indices),
        dtype=np.float32
    )

    values[valid_norms] = (
        dots[valid_norms] / denominators[valid_norms]
    )

    cosine[valid] = values

    # Нулевой item embedding тоже считаем отсутствующим.
    valid_positions = np.flatnonzero(valid)
    missing[valid_positions[~valid_norms]] = 1

    return cosine, missing


# =========================
# PROCESS SPLIT
# =========================

def process_split(split, selected_feed_ids=None):
    item_table = open_embeddings(split)

    files = sorted(
        (ROOT / split).rglob("*.parquet")
    )

    if selected_feed_ids is not None:
        selected_feed_ids = set(
            int(x) for x in selected_feed_ids
        )

    cosine_parts = []
    missing_parts = []
    feed_parts = []
    position_parts = []

    total_feeds = 0
    total_candidates = 0

    print(f"\nProcessing {split}...")

    for file_idx, path in enumerate(files):
        pf = pq.ParquetFile(path)

        for batch in pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=[
                "feed_id",
                "user_embedding",
                "item_id__embedding_idx"
            ]
        ):
            rows = batch.to_pylist()

            for row in rows:
                feed_id = int(row["feed_id"])

                if (
                    selected_feed_ids is not None
                    and feed_id not in selected_feed_ids
                ):
                    continue

                indices = row["item_id__embedding_idx"]

                cosine, missing = calculate_cosine(
                    row["user_embedding"],
                    indices,
                    item_table
                )

                n = len(indices)

                feed_parts.append(
                    np.full(n, feed_id, dtype=np.int64)
                )

                position_parts.append(
                    np.arange(n, dtype=np.int32)
                )

                cosine_parts.append(cosine)
                missing_parts.append(missing)

                total_feeds += 1
                total_candidates += n

        if (file_idx + 1) % 50 == 0:
            print(
                f"  Files: {file_idx + 1}/{len(files)}, "
                f"feeds: {total_feeds:,}, "
                f"candidates: {total_candidates:,}"
            )

    if not cosine_parts:
        raise RuntimeError(
            f"No feeds processed for split={split}"
        )

    result = pd.DataFrame({
        "feed_id": np.concatenate(feed_parts),
        "candidate_idx": np.concatenate(position_parts),
        "embedding_cosine": np.concatenate(cosine_parts),
        "embedding_missing": np.concatenate(missing_parts)
    })

    del item_table

    print(
        f"Finished {split}: "
        f"{total_feeds:,} feeds, "
        f"{total_candidates:,} candidates"
    )

    print(
        "Missing embeddings:",
        int(result["embedding_missing"].sum())
    )

    print(
        "Cosine stats:\n",
        result["embedding_cosine"].describe()
    )

    return result


# =========================
# MAIN
# =========================

def main():
    train_base = pd.read_parquet(
        PREPARED / "train_sample.parquet",
        columns=["feed_id"]
    )

    train_feed_ids = train_base["feed_id"].unique()

    print(
        "Selected train feeds:",
        len(train_feed_ids)
    )

    train_features = process_split(
        "train",
        selected_feed_ids=train_feed_ids
    )

    val_features = process_split("val")

    train_path = (
        PREPARED / "train_embedding_features.parquet"
    )

    val_path = (
        PREPARED / "val_embedding_features.parquet"
    )

    train_features.to_parquet(
        train_path,
        index=False
    )

    val_features.to_parquet(
        val_path,
        index=False
    )

    print("\nSaved:")
    print(train_path)
    print(val_path)


if __name__ == "__main__":
    main()
