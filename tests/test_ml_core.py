"""Exercise the real model and feature transformations."""

import math
from datetime import timedelta
from homeassistant.util import dt as dt_util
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


def populate(store, count=80):
    start = dt_util.utcnow() - timedelta(days=30)
    for i in range(count):
        store.append({
            "timestamp": (start + timedelta(hours=i * 6)).isoformat(),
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


async def test_constant_preferences_select_median(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [])
    start = dt_util.utcnow() - timedelta(days=30)
    def write():
        for i in range(80):
            store.append({"timestamp": (start + timedelta(hours=6*i)).isoformat(),
                          "target_temperature": 20})
    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    assert await model.async_train_model()
    assert model.quality["strategy"] == "median"
    assert model.quality["validation_mae"] == 0


async def test_model_rejects_bad_recent_predictions(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [])
    start = dt_util.utcnow() - timedelta(days=30)
    def write():
        for i in range(80):
            store.append({"timestamp": (start + timedelta(hours=6*i)).isoformat(),
                          "target_temperature": 18 if i < 60 else 24})
    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    assert not await model.async_train_model()
    assert not model.is_trained
    assert model.quality["validation_mae"] > 1
    assert await model.async_predict_temperature({}) is None


async def test_many_changes_on_one_day_are_not_enough(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [])
    start = dt_util.utcnow() - timedelta(days=1)
    def write():
        for i in range(80):
            store.append({"timestamp": (start + timedelta(minutes=i)).isoformat(), "target_temperature": 20})
    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    assert not await model.async_train_model()


@pytest.mark.parametrize(("difference", "fallback_expected"), [(4.0, False), (1.5, True)])
async def test_missing_context_uses_only_validated_fallback(hass, tmp_path, difference, fallback_expected):
    """A context model cannot silently substitute imputed readings for missing context."""
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, ["presence"])
    start = dt_util.utcnow() - timedelta(days=30)

    def write():
        for i in range(80):
            present = (i // 4 + i % 4) % 2
            store.append({
                "timestamp": (start + timedelta(hours=6*i)).isoformat(),
                "presence": "on" if present else "off",
                "target_temperature": 20 + difference * present,
            })

    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=["presence"])
    assert await model.async_train_model()
    assert model.quality["strategy"] == "context"
    assert (model.quality["fallback_strategy"] is not None) is fallback_expected
    off = await model.async_predict_temperature({"presence": "off"})
    on = await model.async_predict_temperature({"presence": "on"})
    assert on - off > difference / 2
    for values in ({}, {"presence": "unavailable"}, {"presence": "unexpected"}):
        result = await model.async_predict_temperature(values)
        assert (result is not None) is fallback_expected


def test_feature_screening_excludes_uninformative_and_limits_features():
    import pandas as pd

    from custom_components.learning_thermostat.ml_core import select_context_features, MAX_CONTEXT_FEATURES

    target = pd.Series([20, 20, 21, 21] * 10)
    frame = pd.DataFrame({
        "presence": ["off", "off", "on", "on"] * 10,
        "noise": [1, 2, 1, 2] * 10,
        "constant": [1] * 40,
        "rare": ["a"] * 39 + ["b"],
    })
    numeric, categorical = select_context_features(
        frame, target, ["noise", "constant"], ["presence", "rare"]
    )
    assert numeric == []
    assert categorical == ["presence"]

    for i in range(MAX_CONTEXT_FEATURES + 3):
        frame[f"feature_{i:02}"] = target
    for i in range(MAX_CONTEXT_FEATURES + 3):
        frame[f"category_{i:02}"] = frame["presence"]
    numeric, categorical = select_context_features(
        frame, target, [c for c in frame if c.startswith("feature_")],
        [c for c in frame if c.startswith("category_")],
    )
    assert len(numeric) + len(categorical) == MAX_CONTEXT_FEATURES


def test_feature_screening_is_safe_for_constant_targets():
    import pandas as pd

    from custom_components.learning_thermostat.ml_core import select_context_features

    frame = pd.DataFrame({"numeric": range(8), "category": ["a", "b"] * 4})
    assert select_context_features(frame, pd.Series([20] * 8), ["numeric"], ["category"]) == ([], [])


def test_screening_detects_nonlinear_and_supported_categories():
    import pandas as pd
    from custom_components.learning_thermostat.ml_core import select_context_features

    x = pd.Series([-2, -1, 0, 1, 2] * 10)
    target = 18 + x ** 2
    frame = pd.DataFrame({"nonlinear": x, "category": x.astype(str)})
    frame.loc[0, "category"] = "singleton"
    numeric, categorical = select_context_features(frame, target, ["nonlinear"], ["category"])
    assert numeric == ["nonlinear"]
    assert categorical == ["category"]
