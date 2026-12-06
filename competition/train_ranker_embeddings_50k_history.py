from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool


ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")
PREPARED = ROOT / "prepared"
MODELS = PREPARED / "models"
MODELS.mkdir(exist_ok=True)

TRAIN_BASE = PREPARED / "train_sample_50k.parquet"
TRAIN_EMB = PREPARED / "train_embedding_features_50k.parquet"
TRAIN_HIST = PREPARED / "train_history_features_50k.parquet"

VAL_BASE = PREPARED / "val_features.parquet"
VAL_EMB = PREPARED / "val_embedding_features.parquet"
VAL_HIST = PREPARED / "val_history_features.parquet"

MODEL_PATH = MODELS / "catboost_embeddings_50k_history.cbm"
PREDICTIONS_PATH = PREPARED / "val_predictions_embeddings_50k_history.parquet"

FEATURES = [
    "f1", "f2", "f3", "f4", "f5",
    "category_id",
    "hist_cat_20", "hist_cat_50", "hist_cat_256",
    "hour_utc",
    "embedding_cosine", "embedding_missing",
    "hist_cat_10", "hist_cat_100", "hist_cat_share_256",
    "hist_cat_last_pos", "hist_cat_decay", "hist_cat_recent",
]
CAT_FEATURES = ["category_id"]


def load_dataset(base_path, emb_path, hist_path, name):
    print(f"\nLoading {name}...")
    base = pd.read_parquet(base_path)
    emb = pd.read_parquet(emb_path)
    hist = pd.read_parquet(hist_path)

    base["candidate_idx"] = (
        base.groupby("feed_id", sort=False).cumcount().astype(np.int32)
    )

    merged = base.merge(
        emb,
        on=["feed_id", "candidate_idx"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    merged = merged.merge(
        hist,
        on=["feed_id", "candidate_idx"],
        how="left",
        validate="one_to_one",
        sort=False,
    )

    # category_id may legitimately be null; the original pipeline maps it to -1.
    required_cols = [
        "embedding_cosine", "embedding_missing",
        "hist_cat_10", "hist_cat_100", "hist_cat_share_256",
        "hist_cat_last_pos", "hist_cat_decay", "hist_cat_recent",
    ]
    missing_cols = [col for col in required_cols if merged[col].isna().any()]
    if missing_cols:
        raise ValueError(f"{name}: missing values in required columns {missing_cols}")

    merged["category_id"] = (
        merged["category_id"].fillna(-1).astype(np.int64).astype(str)
    )
    merged.sort_values(["feed_id", "candidate_idx"], kind="stable", inplace=True)
    merged.reset_index(drop=True, inplace=True)

    print("Merged:", merged.shape)
    print("Feeds:", merged["feed_id"].nunique())
    print("Positives:", int(merged["target"].sum()))
    return merged


def calculate_ndcg_at_30(df):
    scores = df["score"].to_numpy(dtype=np.float64)
    targets = df["target"].to_numpy(dtype=np.int8)
    feed_ids = df["feed_id"].to_numpy()

    boundaries = np.flatnonzero(feed_ids[1:] != feed_ids[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(df)]))
    discounts = 1.0 / np.log2(np.arange(2, 32))
    values = []

    for start, end in zip(starts, ends):
        y = targets[start:end]
        s = scores[start:end]
        positives = int(y.sum())
        if positives == 0:
            values.append(1.0)
            continue
        order = np.lexsort((y, -s))
        top_targets = y[order[:30]]
        dcg = np.sum(top_targets * discounts[:len(top_targets)])
        ideal_positives = min(positives, 30)
        idcg = np.sum(discounts[:ideal_positives])
        values.append(dcg / idcg)

    return float(np.mean(values))


def main():
    train_df = load_dataset(TRAIN_BASE, TRAIN_EMB, TRAIN_HIST, "TRAIN")
    val_df = load_dataset(VAL_BASE, VAL_EMB, VAL_HIST, "VALIDATION")

    train_pool = Pool(
        data=train_df[FEATURES],
        label=train_df["target"],
        group_id=train_df["feed_id"],
        cat_features=CAT_FEATURES,
    )
    val_pool = Pool(
        data=val_df[FEATURES],
        label=val_df["target"],
        group_id=val_df["feed_id"],
        cat_features=CAT_FEATURES,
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
        allow_writing_files=False,
    )

    print("\n========== TRAINING HISTORY MODEL ==========")
    model.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=80,
        use_best_model=True,
        verbose=100,
    )

    scores = model.predict(val_pool)
    result = val_df[["feed_id", "item_id", "target"]].copy()
    result["score"] = scores
    ndcg = calculate_ndcg_at_30(result)

    model.save_model(MODEL_PATH)
    result[["feed_id", "item_id", "target", "score"]].to_parquet(
        PREDICTIONS_PATH, index=False
    )

    importance = model.get_feature_importance(type="PredictionValuesChange")
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": importance,
    }).sort_values("importance", ascending=False)

    print("\n========== RESULT ==========")
    print(f"Custom Validation NDCG@30: {ndcg:.6f}")
    print("Best iteration:", model.get_best_iteration())
    print("\n========== FEATURE IMPORTANCE ==========")
    print(importance_df.to_string(index=False))
    print("\nModel saved:", MODEL_PATH)
    print("Predictions saved:", PREDICTIONS_PATH)


if __name__ == "__main__":
    main()
