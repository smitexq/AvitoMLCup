
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostRanker, Pool


# =========================
# SETTINGS
# =========================

DATA_DIR = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition\prepared"
)

MODEL_DIR = DATA_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_sample.parquet"
VAL_PATH = DATA_DIR / "val_features.parquet"

FEATURES = [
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
]

CAT_FEATURES = ["category_id"]


# =========================
# NDCG@30
# =========================

def calculate_ndcg_at_30(df):
    """
    Среднее NDCG@30 по лентам.
    При равных score отрицательные примеры
    располагаются перед положительными.
    """

    feed_ids = df["feed_id"].to_numpy()
    labels = df["target"].to_numpy()
    scores = df["score"].to_numpy()

    # Границы групп
    boundaries = np.r_[
        0,
        np.flatnonzero(feed_ids[1:] != feed_ids[:-1]) + 1,
        len(feed_ids)
    ]

    discounts = 1.0 / np.log2(
        np.arange(2, 32, dtype=np.float64)
    )

    ndcg_values = []

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        y = labels[start:end]
        s = scores[start:end]

        # Сортировка:
        # 1. score по убыванию
        # 2. при равном score сначала target=0
        order = np.lexsort((y, -s))

        top_labels = y[order[:30]]

        dcg = np.sum(top_labels * discounts[:len(top_labels)])

        n_positive = int(y.sum())

        if n_positive == 0:
            ndcg_values.append(1.0)
            continue

        ideal_length = min(n_positive, 30)

        idcg = np.sum(
            discounts[:ideal_length]
        )

        ndcg_values.append(dcg / idcg)

    return float(np.mean(ndcg_values))


# =========================
# LOAD DATA
# =========================

print("Loading data...")

train_df = pd.read_parquet(TRAIN_PATH)
val_df = pd.read_parquet(VAL_PATH)

print("Train shape:", train_df.shape)
print("Validation shape:", val_df.shape)


# =========================
# PREPARE GROUPS
# =========================

# CatBoost должен получить непрерывные группы.
# Сортируем по feed_id.

train_df.sort_values(
    "feed_id",
    kind="mergesort",
    inplace=True
)

val_df.sort_values(
    "feed_id",
    kind="mergesort",
    inplace=True
)

train_df.reset_index(drop=True, inplace=True)
val_df.reset_index(drop=True, inplace=True)

# Категориальный признак должен иметь
# целочисленный или строковый тип.
train_df["category_id"] = (
    train_df["category_id"].astype("int32")
)

val_df["category_id"] = (
    val_df["category_id"].astype("int32")
)

X_train = train_df[FEATURES]
y_train = train_df["target"].astype("int32")

X_val = val_df[FEATURES]
y_val = val_df["target"].astype("int32")

train_pool = Pool(
    data=X_train,
    label=y_train,
    group_id=train_df["feed_id"],
    cat_features=CAT_FEATURES
)

val_pool = Pool(
    data=X_val,
    label=y_val,
    group_id=val_df["feed_id"],
    cat_features=CAT_FEATURES
)


# =========================
# TRAIN
# =========================

model = CatBoostRanker(
    iterations=600,
    learning_rate=0.08,
    depth=7,

    loss_function="YetiRank",
    eval_metric="NDCG:top=30",

    random_seed=42,
    thread_count=6,

    verbose=100,
    allow_writing_files=False
)

print("\nStarting training...")

model.fit(
    train_pool,
    eval_set=val_pool,
    early_stopping_rounds=80,
    use_best_model=True
)


# =========================
# EVALUATION
# =========================

print("\nPredicting validation...")

val_scores = model.predict(val_pool)

result = val_df[
    ["feed_id", "item_id", "target"]
].copy()

result["score"] = val_scores

ndcg = calculate_ndcg_at_30(result)

print("\n========== RESULTS ==========")
print("Best iteration:", model.best_iteration_)
print("Validation NDCG@30:", round(ndcg, 6))


# =========================
# SAVE
# =========================

model_path = MODEL_DIR / "catboost_baseline.cbm"

model.save_model(model_path)

pred_path = DATA_DIR / "val_predictions.parquet"

result.to_parquet(
    pred_path,
    index=False
)

print("\nModel saved:", model_path)
print("Predictions saved:", pred_path)

print("\nFeature importance:")

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance.sort_values(
    "importance",
    ascending=False,
    inplace=True
)

print(importance.to_string(index=False))
