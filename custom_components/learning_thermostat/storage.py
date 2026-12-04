"""Thread-safe CSV training data, with schema-preserving migrations."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import csv
import os
from pathlib import Path
import tempfile
from threading import RLock

# File operations are brief and executor-only. Sharing the lock across entries
# also protects against a previous entry's executor finishing after a reload.
_STORAGE_LOCK = RLock()


class TrainingStore:
    """Maintain a CSV whose header matches every row."""

    def __init__(self, path: str, features: Sequence[str], *, metadata_fields: Sequence[str] = ()) -> None:
        self.path = Path(path)
        self.fields = list(dict.fromkeys(["timestamp", *features, "target_temperature", *metadata_fields]))

    def initialise(self) -> None:
        """Create or extend the schema without discarding historical columns."""
        with _STORAGE_LOCK:
            self._ensure_schema()

    def _ensure_schema(self) -> list[str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            self._replace(self.fields, [])
            return self.fields
        with self.path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            old = reader.fieldnames or []
            if (
                len(old) != len(set(old))
                or not {"timestamp", "target_temperature"}.issubset(old)
            ):
                raise ValueError("Invalid training CSV header; original file retained")
            fields = list(dict.fromkeys([*old, *self.fields]))
            if fields == old:
                return fields
        self._replace(fields, self._iter_valid_rows())
        return fields

    def _iter_valid_rows(self) -> Iterator[Mapping[str, str]]:
        """Stream existing rows without loading the entire history into memory."""
        with self.path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if None in row or None in row.values():
                    raise ValueError("Malformed training CSV; original file retained")
                yield row

    def _replace(self, fields: list[str], rows: Iterable[Mapping[str, str]]) -> None:
        """Replace the file atomically, retaining the original if writing fails."""
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=self.path.parent,
                delete=False,
            ) as file:
                temp_path = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def append(self, row: Mapping[str, str | float]) -> None:
        """Append using the actual stored header, not the active sensor order."""
        with _STORAGE_LOCK:
            fields = self._ensure_schema()
            with self.path.open("a", encoding="utf-8", newline="") as file:
                csv.DictWriter(file, fieldnames=fields).writerow(row)


def read_training_snapshot(path: str) -> str:
    """Read a consistent training file while excluding concurrent appends."""
    with _STORAGE_LOCK:
        return Path(path).read_text(encoding="utf-8")
