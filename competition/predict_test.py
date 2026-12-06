
from pathlib import Path
from datetime import datetime, timezone
import json
import gc

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from catboost import CatBoostRanker


# ==========================================
# SETTINGS
# ==========================================

ROOT = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition"
)

PREPARED = ROOT / "prepared"

MODEL_PATH = (
    PREPARED / "models" / "catboost_embeddings_50k.cbm"
)

OUTPUT_PATH = PREPARED / "submission.parquet"

BATCH_SIZE = 32

FEATURE_COLUMNS = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "category_id",
    "hist_cat_20",
    "hist_cat_50",
    "hist_cat_256",
    "hour_utc",
    "embedding_cosine",
    "embedding_missing",
]

PARQUET_COLUMNS = [
    "feed_id",
    "timestamp",
    "category_id",
    "f1", "f2", "f3", "f4", "f5",
    "item_id",
    "history__category_id",
    "user_embedding",
    "item_id__embedding_idx",
]


# ==========================================
# FILES AND MODEL
# ==========================================

def get_test_files():
    folder = ROOT / "test"

    files = sorted(folder.rglob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"В папке {folder} нет parquet-файлов"
        )

    return files


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель: {MODEL_PATH}"
        )

    model = CatBoostRanker()
    model.load_model(str(MODEL_PATH))

    print("Модель загружена:", MODEL_PATH)

    model_features = model.feature_names_

    if not model_features:
        model_features = FEATURE_COLUMNS

    if set(model_features) != set(FEATURE_COLUMNS):
        raise ValueError(
            "Состав признаков модели не совпадает с ожидаемым.\n"
            f"Модель: {model_features}\n"
            f"Ожидалось: {FEATURE_COLUMNS}"
        )

    print("Признаки модели:", model_features)

    return model, model_features


# ==========================================
# EMBEDDINGS
# ==========================================

def open_embeddings():
    folder = ROOT / "test" / "item_embeddings"

    meta_path = folder / "data.meta"
    memmap_path = folder / "data.memmap"

    meta = json.loads(
        meta_path.read_text(encoding="utf-8")
    )

    shape = tuple(meta["shape"])
    dtype = np.dtype(meta["dtype"])

    table = np.memmap(
        memmap_path,
        dtype=dtype,
        mode="r",
        shape=shape,
        order=meta["order"]
    )

    print(
        f"Test embeddings: {shape}, dtype={dtype}"
    )

    return table


def calculate_cosine(user_embedding, item_indices, item_table):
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
        raise IndexError(
            "Embedding index exceeds table size"
        )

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

    valid_positions = np.flatnonzero(valid)
    missing[valid_positions[~valid_norms]] = 1

    return cosine, missing


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def make_feed_features(row, item_table):
    categories = row["category_id"]
    history = row["history__category_id"]

    n = len(categories)

    for col in ["f1", "f2", "f3", "f4", "f5"]:
        if len(row[col]) != n:
            raise ValueError(
                f"Неверная длина {col}, feed_id={row['feed_id']}"
            )

    indices = row["item_id__embedding_idx"]

    if len(indices) != n:
        raise ValueError(
            f"Неверная длина embedding indices, "
            f"feed_id={row['feed_id']}"
        )

    hist = np.asarray(
        [
            x if x is not None else -1
            for x in history
        ],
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
        timestamp,
        tz=timezone.utc
    ).hour

    cosine, missing = calculate_cosine(
        row["user_embedding"],
        indices,
        item_table
    )

    result = {
        "feed_id": np.full(
            n, row["feed_id"], dtype=np.int64
        ),

        "item_id": np.asarray(
            row["item_id"], dtype=np.int64
        ),

        "f1": np.asarray(row["f1"], dtype=np.float32),
        "f2": np.asarray(row["f2"], dtype=np.float32),
        "f3": np.asarray(row["f3"], dtype=np.float32),
        "f4": np.asarray(row["f4"], dtype=np.float32),
        "f5": np.asarray(row["f5"], dtype=np.float32),

        "category_id": np.asarray(
            categories, dtype=np.float32
        ),

        "hist_cat_20": history_count(20),
        "hist_cat_50": history_count(50),
        "hist_cat_256": history_count(256),

        "hour_utc": np.full(
            n, hour, dtype=np.float32
        ),

        "embedding_cosine": cosine,
        "embedding_missing": missing,
    }

    return result


# ==========================================
# PREDICTION
# ==========================================

def main():
    print("=" * 50)
    print("TEST PREDICTION")
    print("=" * 50)

    model, model_features = load_model()

    item_table = open_embeddings()

    files = get_test_files()

    print("Test files:", len(files))

    writer = None

    total_feeds = 0
    total_candidates = 0

    try:
        for file_idx, path in enumerate(files):
            print(
                f"\nFile {file_idx + 1}/{len(files)}: "
                f"{path.name}"
            )

            pf = pq.ParquetFile(path)

            for batch in pf.iter_batches(
                batch_size=BATCH_SIZE,
                columns=PARQUET_COLUMNS
            ):
                rows = batch.to_pylist()

                feature_parts = []
                feed_parts = []
                item_parts = []

                for row in rows:
                    features = make_feed_features(
                        row,
                        item_table
                    )

                    n = len(features["feed_id"])

                    feed_parts.append(features["feed_id"])
                    item_parts.append(features["item_id"])

                    feature_parts.append(features)

                    total_feeds += 1
                    total_candidates += n

                if not feature_parts:
                    continue

                # Собираем признаки кандидатов текущего batch.
                data = {}

                for col in FEATURE_COLUMNS:
                    data[col] = np.concatenate(
                        [part[col] for part in feature_parts]
                    )

                X = pd.DataFrame(data)

                # Восстанавливаем порядок признаков модели.
                X = X[model_features]

                # CatBoost требует строковые значения
                # для категориальных признаков.
                cat_indices = model.get_cat_feature_indices()

                for idx in cat_indices:
                    col = model_features[idx]

                    X[col] = (
                        X[col]
                        .fillna(-1)
                        .astype(str)
                    )

                scores = np.asarray(
                    model.predict(X),
                    dtype=np.float32
                ).reshape(-1)

                feed_ids = np.concatenate(feed_parts)
                item_ids = np.concatenate(item_parts)

                if not np.all(np.isfinite(scores)):
                    raise ValueError(
                        "В предсказаниях обнаружены NaN или Inf"
                    )

                output = pd.DataFrame({
                    "feed_id": feed_ids.astype(np.int32),
                    "item_id": item_ids.astype(np.int32),
                    "score": scores.astype(np.float32),
                })

                table = pa.Table.from_pandas(
                    output,
                    preserve_index=False
                )

                if writer is None:
                    writer = pq.ParquetWriter(
                        OUTPUT_PATH,
                        table.schema,
                        compression="zstd"
                    )

                writer.write_table(table)

                del X, output, table
                del feature_parts, feed_parts, item_parts

            print(
                f"  Готово. Всего лент: {total_feeds:,}; "
                f"кандидатов: {total_candidates:,}"
            )

            gc.collect()

    finally:
        if writer is not None:
            writer.close()

    del item_table
    gc.collect()

    # ======================================
    # FINAL VALIDATION
    # ======================================

    print("\n" + "=" * 50)
    print("SUBMISSION VALIDATION")
    print("=" * 50)

    if not OUTPUT_PATH.exists():
        raise RuntimeError(
            "Файл submission не был создан"
        )

    result = pq.read_table(OUTPUT_PATH)

    print("Файл:", OUTPUT_PATH)
    print("Строк:", f"{result.num_rows:,}")
    print("Колонки:", result.column_names)
    print("Обработано лент:", f"{total_feeds:,}")
    print("Кандидатов:", f"{total_candidates:,}")

    if result.num_rows != total_candidates:
        raise ValueError(
            "Количество строк в submission не совпадает "
            "с количеством обработанных кандидатов"
        )

    print("\nТипы колонок:")
    print(result.schema)

    print("\nПервые 5 строк:")
    print(result.slice(0, 5).to_pandas())

    print("\nSubmission успешно создан!")


if __name__ == "__main__":
    main()
