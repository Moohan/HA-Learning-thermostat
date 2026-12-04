"""Exercise the real model and feature transformations."""

import math
from datetime import datetime, timedelta, UTC
from unittest.mock import patch

import pytest

from custom_components.learning_thermostat.ml_core import MLCore, MIN_SAMPLES
from custom_components.learning_thermostat.storage import TrainingStore


@pytest.fixture
def model_and_store(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=["outside", "presence"])
    store = TrainingStore(path, ["outside", "presence"])
    return model, store


def populate(store, count=30):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for i in range(count):
        store.append({
            "timestamp": (start + timedelta(hours=i)).isoformat(),
            "outside": "unavailable" if i % 7 == 0 else str(i % 10),
            "presence": "on" if i % 2 else "off",
            "target_temperature": 20 + i % 2,
        })


async def test_training_prediction_and_reload(hass, tmp_path, model_and_store):
    model, store = model_and_store
    await hass.async_add_executor_job(populate, store)
    assert await model.async_train_model()
    assert model.is_trained
    for features in ({"outside": "3", "presence": "on"}, {"outside": "unknown", "presence": "new"}, {}):
        prediction = await model.async_predict_temperature(features)
        assert prediction is not None and math.isfinite(prediction)
        assert 20 <= prediction <= 21

    loaded = MLCore(hass, str(tmp_path / "training.csv"), str(tmp_path / "model.joblib"), feature_names=["presence", "outside"])
    await loaded.async_initialize()
    assert loaded.is_trained
    changed = MLCore(hass, str(tmp_path / "training.csv"), str(tmp_path / "model.joblib"), feature_names=["presence"])
    await changed.async_initialize()
    assert not changed.is_trained


async def test_insufficient_data(model_and_store, hass):
    model, store = model_and_store
    await hass.async_add_executor_job(populate, store, MIN_SAMPLES - 1)
    assert not await model.async_train_model()
    assert await model.async_predict_temperature({}) is None


async def test_failed_retraining_preserves_model(model_and_store, hass):
    model, store = model_and_store
    await hass.async_add_executor_job(populate, store)
    assert await model.async_train_model()
    with patch.object(model, "_save_model", side_effect=OSError("disk full")):
        assert not await model.async_train_model()
    assert model.is_trained
    assert await model.async_predict_temperature({}) is not None


async def test_time_only_model(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, ["outside", "presence"])
    await hass.async_add_executor_job(populate, store)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    assert await model.async_train_model()
    assert await model.async_predict_temperature({}) is not None
