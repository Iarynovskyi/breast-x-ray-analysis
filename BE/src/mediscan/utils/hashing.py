"""md5 файлів: для маніфесту сплітів і перевірки, що рани порівнянні між собою."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

SPLIT_FILES: tuple[str, ...] = ("strict_train.csv", "strict_val.csv", "strict_test.csv")


def file_md5(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def files_md5(directory: str | Path, names: Iterable[str] = SPLIT_FILES) -> dict[str, str | None]:
    """{ім'я: md5 або None, якщо файлу немає}. Формат збігається з `split_md5` у champion.json."""
    directory = Path(directory)
    return {name: (file_md5(directory / name) if (directory / name).exists() else None) for name in names}
