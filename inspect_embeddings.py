
from pathlib import Path

DATA_ROOT = Path(
    r"D:\PythonProjects\AvitoBootCamp\competition"
)

for split in ["train", "val", "test"]:
    print(f"\n{'=' * 50}")
    print("SPLIT:", split)
    print("=" * 50)

    folder = DATA_ROOT / split

    for meta in folder.rglob("data.meta"):
        print("\nMETA:", meta)
        print("Размер:", meta.stat().st_size, "bytes")

        try:
            content = meta.read_text(
                encoding="utf-8"
            )
            print("Содержимое:")
            print(content[:3000])
        except Exception as e:
            print("Не удалось прочитать как UTF-8:", repr(e))
            print("Первые 128 байт:", meta.read_bytes()[:128])

    for memmap in folder.rglob("data.memmap"):
        print("\nMEMMAP:", memmap)
        print(
            "Размер:",
            f"{memmap.stat().st_size:,}",
            "bytes"
        )
