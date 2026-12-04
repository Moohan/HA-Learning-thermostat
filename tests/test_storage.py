"""Regression tests for training data persistence."""

import csv
from concurrent.futures import ThreadPoolExecutor

import pytest

from custom_components.learning_thermostat.storage import TrainingStore


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_schema_changes(tmp_path):
    """Adding, reordering and removing sensors never shifts CSV values."""
    path = tmp_path / "data.csv"
    first = TrainingStore(str(path), ["a", "b"])
    first.append({"timestamp": "1", "a": "10", "b": "20", "target_temperature": 21})
    second = TrainingStore(str(path), ["b", "a", "c"])
    second.append({"timestamp": "2", "b": "30", "a": "40", "c": "50", "target_temperature": 22})
    third = TrainingStore(str(path), ["c"])
    third.append({"timestamp": "3", "c": "60", "target_temperature": 23})
    assert read_rows(path) == [
        {"timestamp": "1", "a": "10", "b": "20", "c": "", "target_temperature": "21"},
        {"timestamp": "2", "a": "40", "b": "30", "c": "50", "target_temperature": "22"},
        {"timestamp": "3", "a": "", "b": "", "c": "60", "target_temperature": "23"},
    ]


def test_concurrent_appends(tmp_path):
    """Concurrent writes across store instances preserve every observation."""
    path = tmp_path / "data.csv"
    stores = [TrainingStore(str(path), ["a"]) for _ in range(2)]

    def append(i):
        stores[i % 2].append({"timestamp": str(i), "a": str(i), "target_temperature": 20})

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(append, range(100)))
    assert sorted(int(row["a"]) for row in read_rows(path)) == list(range(100))


def test_invalid_header_preserved(tmp_path):
    """Never overwrite an existing file with an invalid schema."""
    path = tmp_path / "data.csv"
    path.write_text("invalid,header\n1,2\n")
    with pytest.raises(ValueError):
        TrainingStore(str(path), ["a"]).initialise()
    assert path.read_text() == "invalid,header\n1,2\n"


def test_malformed_row_during_schema_migration_preserves_file(tmp_path):
    path = tmp_path / "data.csv"
    original = "timestamp,target_temperature\n1,20\n2,21,unexpected\n"
    path.write_text(original)
    with pytest.raises(ValueError):
        TrainingStore(str(path), [], metadata_fields=["observation_source"]).initialise()
    assert path.read_text() == original
    assert list(tmp_path.iterdir()) == [path]
