
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")
VAL_DIR = ROOT / "val" / "impressions"
PREPARED_DIR = ROOT / "prepared"

print("========== 1. VALIDATION FILES ==========")

files = sorted(VAL_DIR.rglob("*.parquet"))

print(f"Найдено Parquet-файлов: {len(files)}")

if not files:
    raise FileNotFoundError(
        f"Не найдены Parquet-файлы в папке: {VAL_DIR}"
    )

print("\nПервый файл:")
print(files[0])

print("\n========== 2. VALIDATION SCHEMA ==========")

pf = pq.ParquetFile(files[0])
print(pf.schema)

print("\n========== 3. VALIDATION SAMPLE ==========")

available_columns = set(pf.schema.names)

columns = ["feed_id", "timestamp"]
columns = [c for c in columns if c in available_columns]

if columns:
    table = pq.read_table(files[0], columns=columns)
    print(table.slice(0, 5).to_pandas())
else:
    print("В файле нет feed_id и timestamp.")

print("\n========== 4. OLD PREDICTIONS ==========")

old_path = PREPARED_DIR / "val_predictions_embeddings.parquet"

if old_path.exists():
    old = pq.read_table(old_path)
    print("Файл:", old_path)
    print("Размер:", old.num_rows)
    print("Схема:")
    print(old.schema)
    print("\nПервые 5 строк:")
    print(old.slice(0, 5).to_pandas())
else:
    print("Файл старых предсказаний не найден:", old_path)

print("\n========== 5. NEW PREDICTIONS ==========")

new_path = PREPARED_DIR / "val_predictions_embeddings_50k.parquet"

if new_path.exists():
    new = pq.read_table(new_path)
    print("Файл:", new_path)
    print("Размер:", new.num_rows)
    print("Схема:")
    print(new.schema)
    print("\nПервые 5 строк:")
    print(new.slice(0, 5).to_pandas())
else:
    print("Файл новых предсказаний не найден:", new_path)

print("\n========== 6. VAL FEATURES ==========")

features_path = PREPARED_DIR / "val_features.parquet"

if features_path.exists():
    features = pq.read_table(features_path)
    print("Файл:", features_path)
    print("Размер:", features.num_rows)
    print("Колонки:", features.column_names)
    print("\nПервые 5 строк:")
    print(features.slice(0, 5).to_pandas())
else:
    print("Файл не найден:", features_path)

print("\n========== DONE ==========")
