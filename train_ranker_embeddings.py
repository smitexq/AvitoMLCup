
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

BASE_FEATURES = [
    "f1", "f2", "f3", "f4", "f5",
    "category_id",
    "hist_cat_20",
    "hist_cat_50",
    "hist_cat_256",
    "hour_utc",
]

EMBEDDING_FEATURES = [
    "embedding_cosine",
    "embedding_missing",
]

FEATURES = BASE_FEATURES + EMBEDDING_FEATURES


# =========================
# LOAD AND MERGE
# =========================

def load_and_merge(split):
    if split == "train":
        base_name = "train_sample.parquet"
    else:
        base_name = "val_features.parquet"

    base = pd.read_parquet(DATA_DIR / base_name)

    emb = pd.read_parquet(
        DATA_DIR / f"{split}_embedding_features.parquet"
    )

    # Восстанавливаем порядковый номер кандидата
    # внутри каждой ленты.
    base["candidate_idx"] = (
        base.groupby("feed_id", sort=False).cumcount()
    )

    result = base.merge(
        emb,
        on=["feed_id", "candidate_idx"],
        how="left",
        validate="one_to_one"
    )

    if result["embedding_cosine"].isna().any():
        raise ValueError(
            f"{split}: есть кандидаты без embedding-признаков"
        )

    if result["embedding_missing"].isna().any():
        raise ValueError(
            f"{split}: есть пропущенные флаги embeddings"
        )

    print(
        f"{split}: {len(result):,} candidates, "
        f"{result['feed_id'].nunique():,} feeds"
    )

    return result


# =========================
# NDCG@30
# =========================

def calculate_ndcg_at_30(df):
    feed_ids = df["feed_id"].to_numpy()
    labels = df["target"].to_numpy()
    scores = df["score"].to_numpy()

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

        # При равном score сначала отрицательные.
        order = np.lexsort((y, -s))

        top_labels = y[order[:30]]

        dcg = np.sum(
            top_labels * discounts[:len(top_labels)]
        )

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
# MAIN
# =========================

def main():
    train_df = load_and_merge("train")
    val_df = load_and_merge("val")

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
        X_train,
        label=y_train,
        group_id=train_df["feed_id"],
        cat_features=["category_id"]
    )

    val_pool = Pool(
        X_val,
        label=y_val,
        group_id=val_df["feed_id"],
        cat_features=["category_id"]
    )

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

    print("\nStarting training with embeddings...")

    model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=80,
        use_best_model=True
    )

    print("\nPredicting validation...")

    scores = model.predict(val_pool)

    result = val_df[
        ["feed_id", "item_id", "target"]
    ].copy()

    result["score"] = scores

    ndcg = calculate_ndcg_at_30(result)

    print("\n========== RESULTS ==========")
    print("Best iteration:", model.best_iteration_)
    print("Validation NDCG@30:", round(ndcg, 6))

    model.save_model(
        MODEL_DIR / "catboost_embeddings.cbm"
    )

    result.to_parquet(
        DATA_DIR / "val_predictions_embeddings.parquet",
        index=False
    )

    importance = model.get_feature_importance(
        type="PredictionValuesChange"
    )

    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": importance
    }).sort_values(
        "importance",
        ascending=False
    )

    print("\nFeature importance:")
    print(importance_df.to_string(index=False))

    print("\nModel and predictions saved.")


if __name__ == "__main__":
    main()
