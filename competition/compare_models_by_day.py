
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")
VAL_DIR = ROOT / "val" / "impressions"
PREPARED = ROOT / "prepared"

OLD_PATH = PREPARED / "val_predictions_embeddings.parquet"
NEW_PATH = PREPARED / "val_predictions_embeddings_50k.parquet"


def ndcg_at_30(targets, scores, k=30):
    """NDCG@30 с отрицательными объектами перед положительными при равных score."""

    targets = np.asarray(targets, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    # Сортировка: score по убыванию, target по возрастанию.
    # При равных score отрицательные идут раньше положительных.
    order = np.lexsort((targets, -scores))

    top_targets = targets[order[:k]]

    discounts = 1.0 / np.log2(np.arange(2, len(top_targets) + 2))
    dcg = np.sum((2 ** top_targets - 1) * discounts)

    ideal_targets = np.sort(targets)[::-1][:k]
    ideal_discounts = 1.0 / np.log2(
        np.arange(2, len(ideal_targets) + 2)
    )
    ideal_dcg = np.sum((2 ** ideal_targets - 1) * ideal_discounts)

    if ideal_dcg == 0:
        return 1.0

    return dcg / ideal_dcg


def calculate_feed_ndcg(df, score_column):
    values = []

    for _, group in df.groupby("feed_id", sort=False):
        values.append(
            ndcg_at_30(
                group["target"].to_numpy(),
                group[score_column].to_numpy()
            )
        )

    return np.asarray(values)


print("========== 1. ЧИТАЕМ ДАТЫ ВАЛИДАЦИИ ==========")

files = sorted(VAL_DIR.rglob("*.parquet"))

if not files:
    raise FileNotFoundError(f"Нет файлов в {VAL_DIR}")

date_parts = []

for i, path in enumerate(files, 1):
    table = pq.read_table(
        path,
        columns=["feed_id", "timestamp"]
    )
    date_parts.append(table.to_pandas())

    if i % 10 == 0 or i == len(files):
        print(f"Прочитано файлов: {i}/{len(files)}")

dates = pd.concat(date_parts, ignore_index=True)

if dates["feed_id"].duplicated().any():
    raise ValueError("Обнаружены повторяющиеся feed_id в исходной валидации")

dates["date"] = pd.to_datetime(
    dates["timestamp"],
    unit="s",
    utc=True
).dt.strftime("%Y-%m-%d")

print("\nКоличество лент по датам:")
print(dates.groupby("date")["feed_id"].nunique())


print("\n========== 2. ЧИТАЕМ ПРЕДСКАЗАНИЯ ==========")

old = pd.read_parquet(OLD_PATH)
new = pd.read_parquet(NEW_PATH)

print("Old:", old.shape)
print("New:", new.shape)

required = {"feed_id", "item_id", "target", "score"}

for name, df in [("old", old), ("new", new)]:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name}: отсутствуют колонки {missing}")

    if df[list(required)].isnull().any().any():
        raise ValueError(f"{name}: обнаружены пропуски")

if len(old) != len(new):
    raise ValueError("Размеры файлов предсказаний не совпадают")

# Проверяем, что обе модели предсказывают одни и те же объекты
same_candidates = (
    old["feed_id"].equals(new["feed_id"])
    and old["item_id"].equals(new["item_id"])
    and old["target"].equals(new["target"])
)

if not same_candidates:
    raise ValueError(
        "Порядок или состав кандидатов в старом и новом файлах различается"
    )

if not np.isfinite(old["score"]).all():
    raise ValueError("В старых score есть NaN или inf")

if not np.isfinite(new["score"]).all():
    raise ValueError("В новых score есть NaN или inf")

print("Кандидаты и метки совпадают.")


print("\n========== 3. ДОБАВЛЯЕМ ДАТЫ ==========")

old = old.merge(
    dates[["feed_id", "date"]],
    on="feed_id",
    how="left",
    validate="many_to_one"
)

new = new.merge(
    dates[["feed_id", "date"]],
    on="feed_id",
    how="left",
    validate="many_to_one"
)

if old["date"].isna().any() or new["date"].isna().any():
    raise ValueError("Не для всех лент удалось определить дату")

print("Даты успешно добавлены.")


print("\n========== 4. СЧИТАЕМ NDCG@30 ==========")

old["old_score"] = old["score"]
new["new_score"] = new["score"]

old_result = {}
new_result = {}

for date in sorted(old["date"].unique()):
    old_day = old[old["date"] == date]
    new_day = new[new["date"] == date]

    old_values = calculate_feed_ndcg(old_day, "old_score")
    new_values = calculate_feed_ndcg(new_day, "new_score")

    old_result[date] = old_values.mean()
    new_result[date] = new_values.mean()

    print(f"\nДата: {date}")
    print(f"  Лент: {len(old_values)}")
    print(f"  Старая модель: {old_result[date]:.6f}")
    print(f"  Новая модель:  {new_result[date]:.6f}")
    print(f"  Разница:       {new_result[date] - old_result[date]:+.6f}")


print("\n========== 5. ОБЩИЙ РЕЗУЛЬТАТ ==========")

old_all = calculate_feed_ndcg(old, "old_score")
new_all = calculate_feed_ndcg(new, "new_score")

print(f"Старая модель: {old_all.mean():.6f}")
print(f"Новая модель:  {new_all.mean():.6f}")
print(f"Разница:       {new_all.mean() - old_all.mean():+.6f}")

print("\n========== ГОТОВО ==========")
