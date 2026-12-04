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


def test_recency_weights_have_expected_half_life():
    import pandas as pd

    from custom_components.learning_thermostat.ml_core import recency_weights

    reference = pd.Timestamp("2026-12-01T00:00:00Z")
    timestamps = pd.Series([reference, reference - pd.Timedelta(days=45),
                            reference - pd.Timedelta(days=90)])
    assert list(recency_weights(timestamps, reference)) == pytest.approx([1, 0.5, 0.25])


async def test_recency_adapts_constant_model(hass, tmp_path):
    """Recent stable preferences should outweigh older observations."""
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [])
    now = dt_util.utcnow()

    def write():
        for i in range(40):
            store.append({"timestamp": (now - timedelta(days=150-i)).isoformat(),
                          "target_temperature": 19})
        for i in range(40):
            store.append({"timestamp": (now - timedelta(days=40-i)).isoformat(),
                          "target_temperature": 21})

    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    assert await model.async_train_model()
    assert model.quality["strategy"] == "median"
    assert await model.async_predict_temperature({}) == pytest.approx(21)


def test_median_estimator_honours_sample_weights():
    """Regression test for the actual supported scikit-learn estimator."""
    import pandas as pd

    frame = pd.DataFrame({"time_sin": [0, 0, 0], "time_cos": [1, 1, 1], "day_of_week": [0, 1, 2]})
    model = MLCore._pipeline("median", [], [])
    model.fit(frame, [18, 20, 22], regressor__sample_weight=[1, 1, 8])
    assert model.predict(frame)[0] == pytest.approx(22)


async def test_inferred_observations_cannot_unlock_control(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [], metadata_fields=["observation_source"])
    start = dt_util.utcnow() - timedelta(days=30)

    def write():
        for i in range(80):
            store.append({
                "timestamp": (start + timedelta(hours=6*i)).isoformat(),
                "target_temperature": 20,
                "observation_source": "direct" if i < 10 else "sustained",
            })

    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[], include_sustained=True)
    assert not await model.async_train_model()
    assert not model.is_trained


async def test_sustained_evidence_is_weak_and_never_validation(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, [], metadata_fields=["observation_source"])
    start = dt_util.utcnow() - timedelta(days=30)

    def write():
        for i in range(80):
            when = start + timedelta(hours=6*i)
            store.append({"timestamp": when.isoformat(), "target_temperature": 20})
            store.append({
                "timestamp": (when + timedelta(hours=1)).isoformat(),
                "target_temperature": 24, "observation_source": "sustained",
            })

    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[], include_sustained=True)
    assert await model.async_train_model()
    assert model.quality["sample_count"] == 80
    assert model.quality["sustained_sample_count"] == 80
    assert model.quality["validation_mae"] == 0
    assert await model.async_predict_temperature({}) == pytest.approx(20)

    disabled = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[])
    await disabled.async_initialize()
    assert not disabled.is_trained
    assert await disabled.async_train_model()
    assert disabled.quality["sustained_sample_count"] == 0


async def test_weak_only_category_is_not_known(hass, tmp_path):
    path = str(tmp_path / "training.csv")
    store = TrainingStore(path, ["presence"], metadata_fields=["observation_source"])
    start = dt_util.utcnow() - timedelta(days=30)

    def write():
        for i in range(80):
            when = start + timedelta(hours=6*i)
            present = (i // 4 + i % 4) % 2
            store.append({"timestamp": when.isoformat(), "presence": "on" if present else "off",
                          "target_temperature": 18 + 4 * present, "observation_source": "direct"})
            store.append({"timestamp": (when + timedelta(hours=1)).isoformat(),
                          "presence": "weak_only", "target_temperature": 20, "observation_source": "sustained"})

    await hass.async_add_executor_job(write)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=["presence"], include_sustained=True)
    assert await model.async_train_model()
    assert model.quality["strategy"] == "context"
    assert model._model.known_categories["presence"] == frozenset({"on", "off"})
    assert await model.async_predict_temperature({"presence": "weak_only"}) is None


def test_context_requires_every_selected_sensor():
    from types import SimpleNamespace

    model = SimpleNamespace(numeric=("a", "b", "c"), categorical=("occupancy",),
                            known_categories={"occupancy": frozenset({"on", "off"})})
    values = {"a": "1", "b": "2", "c": "3", "occupancy": "on"}
    assert MLCore._context_available(model, values)
    for name in values:
        assert not MLCore._context_available(model, {**values, name: "unavailable"})
    assert not MLCore._context_available(model, {**values, "occupancy": "unexpected"})
