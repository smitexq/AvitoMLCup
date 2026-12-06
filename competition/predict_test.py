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

ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")
PREPARED = ROOT / "prepared"

MODEL_PATH = PREPARED / "models" / "catboost_embeddings_50k_history.cbm"
OUTPUT_PATH = PREPARED / "submission_50k_history.parquet"

BATCH_SIZE = 32

# Порядок и состав должны совпадать с train_ranker_embeddings_50k_history.py.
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
    "hist_cat_10",
    "hist_cat_100",
    "hist_cat_share_256",
    "hist_cat_last_pos",
    "hist_cat_decay",
    "hist_cat_recent",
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

    # item_embeddings не является parquet, но исключим его на всякий случай.
    files = [p for p in files if "item_embeddings" not in p.parts]

    if not files:
        raise FileNotFoundError(f"В папке {folder} нет parquet-файлов")

    return files


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найдена модель: {MODEL_PATH}")

    model = CatBoostRanker()
    model.load_model(str(MODEL_PATH))

    print("Модель загружена:", MODEL_PATH)

    model_features = model.feature_names_
    if not model_features:
        raise ValueError("У модели отсутствует список feature_names_")

    if model_features != FEATURE_COLUMNS:
        raise ValueError(
            "Состав или порядок признаков модели не совпадает с predict_test.\n"
            f"Модель:   {model_features}\n"
            f"Ожидалось: {FEATURE_COLUMNS}"
        )

    print("Признаки модели проверены:", len(model_features))
    return model, model_features


# ==========================================
# EMBEDDINGS
# ==========================================

def open_embeddings():
    folder = ROOT / "test" / "item_embeddings"
    meta_path = folder / "data.meta"
    memmap_path = folder / "data.memmap"

    if not meta_path.exists() or not memmap_path.exists():
        raise FileNotFoundError(f"Не найдены файлы embeddings в {folder}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    shape = tuple(meta["shape"])
    dtype = np.dtype(meta["dtype"])

    table = np.memmap(
        memmap_path,
        dtype=dtype,
        mode="r",
        shape=shape,
        order=meta["order"]
    )

    print(f"Test embeddings: {shape}, dtype={dtype}")
    return table


def calculate_cosine(user_embedding, item_indices, item_table):
    indices = np.asarray(item_indices, dtype=np.int64)
    n = len(indices)

    cosine = np.zeros(n, dtype=np.float32)
    missing = (indices < 0).astype(np.int8)

    valid = indices >= 0
    if not np.any(valid):
        return cosine, missing

    user = np.asarray(user_embedding, dtype=np.float32)
    user_norm = np.linalg.norm(user)

    if user_norm == 0:
        missing[:] = 1
        return cosine, missing

    valid_indices = indices[valid]
    if valid_indices.max() >= item_table.shape[0]:
        raise IndexError("Embedding index exceeds table size")

    item_vectors = np.asarray(item_table[valid_indices], dtype=np.float32)
    dots = item_vectors @ user
    item_norms = np.linalg.norm(item_vectors, axis=1)
    denominators = user_norm * item_norms

    valid_norms = denominators > 0
    values = np.zeros(len(valid_indices), dtype=np.float32)
    values[valid_norms] = dots[valid_norms] / denominators[valid_norms]

    cosine[valid] = values

    valid_positions = np.flatnonzero(valid)
    missing[valid_positions[~valid_norms]] = 1

    return cosine, missing


# ==========================================
# HISTORY FEATURES
# ==========================================

def calculate_history_features(categories, history):
    """
    Рассчитывает history-признаки для каждого кандидата в ленте.

    История упорядочена от новых событий к старым.
    Позиции начинаются с 0.
    Не-null и неотрицательные категории считаются валидными.
    """
    n = len(categories)

    # Сохраняем пропуски как -1; валидные значения — целые category_id.
    hist_values = [
        -1 if value is None else int(value)
        for value in history
    ]
    hist = np.asarray(hist_values, dtype=np.int64)

    valid_hist = hist >= 0
    valid_count = int(valid_hist.sum())

    # Все окна короче фактической истории автоматически обрезаются.
    hist10 = hist[:10]
    hist20 = hist[:20]
    hist50 = hist[:50]
    hist100 = hist[:100]
    hist256 = hist[:256]

    # Матрица кандидатов × история. Для текущих размеров истории
    # (не более 256) это небольшая временная матрица.
    candidate_values = np.asarray(
        [-1 if value is None else int(value) for value in categories],
        dtype=np.int64
    )
    valid_candidates = candidate_values >= 0

    def count_in_window(window_values):
        if len(window_values) == 0:
            return np.zeros(n, dtype=np.float32)
        return (
            (candidate_values[:, None] == window_values[None, :])
            .sum(axis=1)
            .astype(np.float32)
            * valid_candidates.astype(np.float32)
        )

    hist_cat_10 = count_in_window(hist10)
    hist_cat_20 = count_in_window(hist20)
    hist_cat_50 = count_in_window(hist50)
    hist_cat_100 = count_in_window(hist100)
    hist_cat_256 = count_in_window(hist256)

    # Доля событий валидной истории, относящихся к категории кандидата.
    if valid_count > 0:
        hist_cat_share_256 = hist_cat_256 / np.float32(valid_count)
    else:
        hist_cat_share_256 = np.zeros(n, dtype=np.float32)

    # Позиция самого свежего совпадения. 257 означает, что совпадения нет.
    hist_cat_last_pos = np.full(n, 257, dtype=np.float32)
    if len(hist256) > 0 and np.any(valid_candidates):
        matches = (
            (candidate_values[:, None] == hist256[None, :])
            & (hist256[None, :] >= 0)
        )
        has_match = matches.any(axis=1) & valid_candidates
        first_positions = np.argmax(matches, axis=1)
        hist_cat_last_pos[has_match] = first_positions[has_match].astype(np.float32)

    # Экспоненциальное затухание по позиции: самая свежая запись имеет pos=0.
    positions = np.arange(len(hist256), dtype=np.float32)
    decay_weights = np.exp(-positions / np.float32(50.0)).astype(np.float32)

    if len(hist256) > 0 and np.any(valid_candidates):
        matches = (
            (candidate_values[:, None] == hist256[None, :])
            & (hist256[None, :] >= 0)
        )
        hist_cat_decay = (matches * decay_weights[None, :]).sum(axis=1).astype(np.float32)
        hist_cat_decay *= valid_candidates.astype(np.float32)
    else:
        hist_cat_decay = np.zeros(n, dtype=np.float32)

    hist_cat_recent = (hist_cat_10 > 0).astype(np.float32)

    return {
        "hist_cat_10": hist_cat_10,
        "hist_cat_20": hist_cat_20,
        "hist_cat_50": hist_cat_50,
        "hist_cat_100": hist_cat_100,
        "hist_cat_256": hist_cat_256,
        "hist_cat_share_256": hist_cat_share_256.astype(np.float32),
        "hist_cat_last_pos": hist_cat_last_pos,
        "hist_cat_decay": hist_cat_decay,
        "hist_cat_recent": hist_cat_recent,
    }


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def make_feed_features(row, item_table):
    categories = row["category_id"]
    history = row["history__category_id"]
    n = len(categories)

    for col in ["f1", "f2", "f3", "f4", "f5"]:
        if len(row[col]) != n:
            raise ValueError(f"Неверная длина {col}, feed_id={row['feed_id']}")

    indices = row["item_id__embedding_idx"]
    if len(indices) != n:
        raise ValueError(
            f"Неверная длина embedding indices, feed_id={row['feed_id']}"
        )

    hist = np.asarray(
        [-1 if x is None else int(x) for x in history],
        dtype=np.int64
    )

    def history_count(window):
        recent = hist[:window]
        candidate_values = np.asarray(
            [-1 if c is None else int(c) for c in categories],
            dtype=np.int64
        )
        valid_candidates = candidate_values >= 0

        if len(recent) == 0:
            return np.zeros(n, dtype=np.float32)

        return (
            (candidate_values[:, None] == recent[None, :])
            .sum(axis=1)
            .astype(np.float32)
            * valid_candidates.astype(np.float32)
        )

    history_features = calculate_history_features(categories, history)

    timestamp = row["timestamp"]
    hour = datetime.fromtimestamp(timestamp, tz=timezone.utc).hour

    cosine, missing = calculate_cosine(
        row["user_embedding"],
        indices,
        item_table
    )

    result = {
        "feed_id": np.full(n, row["feed_id"], dtype=np.int64),
        "item_id": np.asarray(row["item_id"], dtype=np.int64),

        "f1": np.asarray(row["f1"], dtype=np.float32),
        "f2": np.asarray(row["f2"], dtype=np.float32),
        "f3": np.asarray(row["f3"], dtype=np.float32),
        "f4": np.asarray(row["f4"], dtype=np.float32),
        "f5": np.asarray(row["f5"], dtype=np.float32),

        "category_id": np.asarray(
            [-1 if c is None else c for c in categories],
            dtype=np.float32
        ),

        "hist_cat_20": history_features["hist_cat_20"],
        "hist_cat_50": history_features["hist_cat_50"],
        "hist_cat_256": history_features["hist_cat_256"],
        "hist_cat_10": history_features["hist_cat_10"],
        "hist_cat_100": history_features["hist_cat_100"],
        "hist_cat_share_256": history_features["hist_cat_share_256"],
        "hist_cat_last_pos": history_features["hist_cat_last_pos"],
        "hist_cat_decay": history_features["hist_cat_decay"],
        "hist_cat_recent": history_features["hist_cat_recent"],

        "hour_utc": np.full(n, hour, dtype=np.float32),
        "embedding_cosine": cosine,
        "embedding_missing": missing,
    }

    return result


# ==========================================
# PREDICTION
# ==========================================

def main():
    print("=" * 60)
    print("TEST PREDICTION — HISTORY MODEL")
    print("=" * 60)

    model, model_features = load_model()
    item_table = open_embeddings()
    files = get_test_files()

    print("Test files:", len(files))

    writer = None
    total_feeds = 0
    total_candidates = 0

    try:
        for file_idx, path in enumerate(files):
            print(f"\nFile {file_idx + 1}/{len(files)}: {path.name}")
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
                    features = make_feed_features(row, item_table)
                    n = len(features["feed_id"])

                    feed_parts.append(features["feed_id"])
                    item_parts.append(features["item_id"])
                    feature_parts.append(features)

                    total_feeds += 1
                    total_candidates += n

                if not feature_parts:
                    continue

                data = {
                    col: np.concatenate([part[col] for part in feature_parts])
                    for col in FEATURE_COLUMNS
                }

                X = pd.DataFrame(data)
                X = X[model_features]

                # Категориальные признаки приводим к строкам так же, как при обучении.
                cat_indices = model.get_cat_feature_indices()
                for idx in cat_indices:
                    col = model_features[idx]
                    X[col] = X[col].fillna(-1).astype(str)

                scores = np.asarray(model.predict(X), dtype=np.float32).reshape(-1)

                feed_ids = np.concatenate(feed_parts)
                item_ids = np.concatenate(item_parts)

                if len(scores) != len(feed_ids):
                    raise ValueError("Число score не совпадает с числом кандидатов")

                if not np.all(np.isfinite(scores)):
                    raise ValueError("В предсказаниях обнаружены NaN или Inf")

                output = pd.DataFrame({
                    "feed_id": feed_ids.astype(np.int32),
                    "item_id": item_ids.astype(np.int32),
                    "score": scores.astype(np.float32),
                })

                table = pa.Table.from_pandas(output, preserve_index=False)

                if writer is None:
                    writer = pq.ParquetWriter(
                        OUTPUT_PATH,
                        table.schema,
                        compression="zstd"
                    )

                writer.write_table(table)

                del X, output, table
                del feature_parts, feed_parts, item_parts, data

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

    print("\n" + "=" * 60)
    print("SUBMISSION VALIDATION")
    print("=" * 60)

    if not OUTPUT_PATH.exists():
        raise RuntimeError("Файл submission не был создан")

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

    if result.column_names != ["feed_id", "item_id", "score"]:
        raise ValueError("Неверный набор колонок submission")

    print("\nТипы колонок:")
    print(result.schema)
    print("\nПервые 5 строк:")
    print(result.slice(0, 5).to_pandas())
    print("\nSubmission успешно создан!")


if __name__ == "__main__":
    main()
