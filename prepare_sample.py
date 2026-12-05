
from pathlib import Path
from datetime import datetime, timezone
import random

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# =========================
# SETTINGS
# =========================

DATA_ROOT = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition"
)

OUTPUT_DIR = DATA_ROOT / "prepared"
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_FEEDS = 10_000
SEED = 42
BATCH_SIZE = 64

CANDIDATE_COLUMNS = [
    "feed_id",
    "timestamp",
    "category_id",
    "f1", "f2", "f3", "f4", "f5",
    "target",
    "item_id",
    "history__category_id",
]

FEATURE_COLUMNS = [
    "f1", "f2", "f3", "f4", "f5",
    "category_id",
    "hist_cat_20",
    "hist_cat_50",
    "hist_cat_256",
    "hour_utc",
]


# =========================
# HELPERS
# =========================

def get_files(split):
    folder = DATA_ROOT / split

    if not folder.exists():
        raise FileNotFoundError(
            f"Не найдена папка: {folder}"
        )

    files = sorted(folder.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"В папке {folder} нет parquet-файлов"
        )

    return files


def sample_train_rows(files, sample_size, seed):
    """
    Reservoir sampling:
    выбираем случайные строки, сохраняя
    только пары (номер файла, номер строки).
    """

    rng = random.Random(seed)
    reservoir = []
    total = 0

    print("\nВыбираем случайные train-ленты...")

    for file_idx, path in enumerate(files):
        pf = pq.ParquetFile(path)
        row_idx = 0

        for batch in pf.iter_batches(
            batch_size=1024,
            columns=["feed_id"]
        ):
            n = batch.num_rows

            for local_idx in range(n):
                location = (file_idx, row_idx + local_idx)
                total += 1

                if len(reservoir) < sample_size:
                    reservoir.append(location)
                else:
                    j = rng.randrange(total)
                    if j < sample_size:
                        reservoir[j] = location

            row_idx += n

        if (file_idx + 1) % 50 == 0:
            print(
                f"  Файлов: {file_idx + 1}/{len(files)}, "
                f"строк просмотрено: {total:,}"
            )

    if len(reservoir) < sample_size:
        print(
            f"Внимание: найдено только {len(reservoir)} лент"
        )

    selected = {}

    for file_idx, row_idx in reservoir:
        selected.setdefault(file_idx, set()).add(row_idx)

    print(
        f"Выбрано {len(reservoir):,} лент "
        f"из {total:,}"
    )

    return selected


def make_feed_features(row):
    """
    Превращает одну ленту в таблицу признаков
    по кандидатам этой ленты.
    """

    categories = row["category_id"]
    history = row["history__category_id"]

    targets = row["target"]

    n = len(categories)

    if len(targets) != n:
        raise ValueError("category_id и target разной длины")

    for col in ["f1", "f2", "f3", "f4", "f5"]:
        if len(row[col]) != n:
            raise ValueError(f"Неверная длина {col}")

    cat = np.asarray(categories, dtype=np.float32)

    hist = np.asarray(
        [x if x is not None else -1 for x in history],
        dtype=np.int16
    )

    def history_count(window):
        recent = hist[:window]

        return np.asarray(
            [
                np.sum(recent == int(c))
                if c is not None else 0
                for c in categories
            ],
            dtype=np.float32
        )

    timestamp = row["timestamp"]

    hour = datetime.fromtimestamp(
        timestamp, tz=timezone.utc
    ).hour

    result = {
        "feed_id": np.full(n, row["feed_id"], dtype=np.int64),
        "target": np.asarray(targets, dtype=np.int8),
        "item_id": np.asarray(row["item_id"], dtype=np.int64),
        "f1": np.asarray(row["f1"], dtype=np.float32),
        "f2": np.asarray(row["f2"], dtype=np.float32),
        "f3": np.asarray(row["f3"], dtype=np.float32),
        "f4": np.asarray(row["f4"], dtype=np.float32),
        "f5": np.asarray(row["f5"], dtype=np.float32),
        "category_id": cat,
        "hist_cat_20": history_count(20),
        "hist_cat_50": history_count(50),
        "hist_cat_256": history_count(256),
        "hour_utc": np.full(n, hour, dtype=np.float32),
    }

    return result


def process_split(split, files, selected=None):
    """
    selected=None означает обработку всех строк.
    Иначе обрабатываются только выбранные индексы.
    """

    chunks = {key: [] for key in [
        "feed_id", "target", "item_id", *FEATURE_COLUMNS
    ]}

    total_feeds = 0
    total_candidates = 0

    print(f"\nОбрабатываем {split}...")

    for file_idx, path in enumerate(files):
        if selected is not None:
            wanted = selected.get(file_idx, set())

            if not wanted:
                continue
        else:
            wanted = None

        pf = pq.ParquetFile(path)
        global_row_idx = 0

        for batch in pf.iter_batches(
            batch_size=BATCH_SIZE,
            columns=CANDIDATE_COLUMNS
        ):
            rows = batch.to_pylist()

            for local_idx, row in enumerate(rows):
                current_idx = global_row_idx + local_idx

                if (
                    wanted is not None
                    and current_idx not in wanted
                ):
                    continue

                features = make_feed_features(row)

                for key in chunks:
                    chunks[key].append(features[key])

                total_feeds += 1
                total_candidates += len(features["target"])

            global_row_idx += len(rows)

        if (file_idx + 1) % 50 == 0:
            print(
                f"  Файлов: {file_idx + 1}/{len(files)}, "
                f"лент: {total_feeds:,}, "
                f"кандидатов: {total_candidates:,}"
            )

    print(
        f"Обработано лент: {total_feeds:,}; "
        f"кандидатов: {total_candidates:,}"
    )

    arrays = {
        key: np.concatenate(values)
        for key, values in chunks.items()
        if values
    }

    df = pd.DataFrame(arrays)

    return df


# =========================
# MAIN
# =========================

def main():
    train_files = get_files("train")
    val_files = get_files("val")

    print("Train files:", len(train_files))
    print("Val files:", len(val_files))

    selected = sample_train_rows(
        train_files,
        TRAIN_FEEDS,
        SEED
    )

    train_df = process_split(
        "train",
        train_files,
        selected
    )

    val_df = process_split(
        "val",
        val_files
    )

    train_path = OUTPUT_DIR / "train_sample.parquet"
    val_path = OUTPUT_DIR / "val_features.parquet"

    train_df.to_parquet(
        train_path,
        index=False
    )

    val_df.to_parquet(
        val_path,
        index=False
    )

    print("\n=== RESULT ===")
    print("Train:", train_df.shape)
    print("Validation:", val_df.shape)

    print(
        "Train positives:",
        int(train_df["target"].sum())
    )

    print(
        "Validation positives:",
        int(val_df["target"].sum())
    )

    print("Saved:", train_path)
    print("Saved:", val_path)

    print("\nTrain feature preview:")
    print(train_df[FEATURE_COLUMNS].describe().round(3))


if __name__ == "__main__":
    main()
