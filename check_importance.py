
from pathlib import Path
import pandas as pd

from catboost import CatBoostRanker, Pool

DATA_DIR = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition\prepared"
)

FEATURES = [
    "f1", "f2", "f3", "f4", "f5",
    "category_id",
    "hist_cat_20",
    "hist_cat_50",
    "hist_cat_256",
    "hour_utc",
]

df = pd.read_parquet(
    DATA_DIR / "train_sample.parquet"
)

df.sort_values("feed_id", inplace=True)
df.reset_index(drop=True, inplace=True)

df["category_id"] = df["category_id"].astype("int32")

pool = Pool(
    df[FEATURES],
    label=df["target"],
    group_id=df["feed_id"],
    cat_features=["category_id"]
)

model = CatBoostRanker()
model.load_model(
    DATA_DIR / "models" / "catboost_baseline.cbm"
)

for importance_type in [
    "PredictionValuesChange",
    "LossFunctionChange"
]:
    print(f"\n=== {importance_type} ===")

    try:
        values = model.get_feature_importance(
            data=pool,
            type=importance_type
        )

        result = pd.DataFrame({
            "feature": FEATURES,
            "importance": values
        })

        print(
            result.sort_values(
                "importance",
                ascending=False
            ).to_string(index=False)
        )

    except Exception as e:
        print("Не удалось рассчитать:", repr(e))
