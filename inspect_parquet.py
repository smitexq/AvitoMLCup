
from pathlib import Path
import pyarrow.parquet as pq

DATA_ROOT = Path(r"D:\PythonProjects\AvitoBootCamp\competition")

# Ищем первый parquet-файл из train
files = [
    p for p in (DATA_ROOT / "train").rglob("*.parquet")
    if p.is_file()
]

if not files:
    raise FileNotFoundError(
        f"Не найдены parquet-файлы в {DATA_ROOT / 'train'}"
    )

path = files[0]
print(f"Файл: {path}")

pf = pq.ParquetFile(path)

print("\n=== SCHEMA ===")
print(pf.schema)

print("\n=== METADATA ===")
print("Row groups:", pf.metadata.num_row_groups)
print("Rows:", pf.metadata.num_rows)
print("Columns:", pf.schema.names)

print("\n=== FIRST ROW ===")
batch = next(pf.iter_batches(batch_size=1))
row = batch.to_pylist()[0]

for key, value in row.items():
    print(f"\n{key}:")
    print("  type:", type(value).__name__)

    if isinstance(value, list):
        print("  length:", len(value))
        print("  first 5:", value[:5])
    else:
        print("  value:", repr(value)[:300])
