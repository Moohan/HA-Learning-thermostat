"""Exercise real model predictions and controller behaviour together."""

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from homeassistant.components.climate import HVACMode
from homeassistant.const import UnitOfTemperature
from homeassistant.core import Context, Event
from homeassistant.util import dt as dt_util

from custom_components.learning_thermostat.climate import LearningThermostat, PRESET_CONTROLLING
from custom_components.learning_thermostat.ml_core import MLCore
from custom_components.learning_thermostat.storage import TrainingStore


@pytest.fixture
async def simulated_thermostat(hass, tmp_path):
    """Fit a real model to occupied and empty periods across several weeks."""
    path = str(tmp_path / "training.csv")
    feature = "binary_sensor_occupied"
    store = TrainingStore(path, [feature])
    start = dt_util.utcnow() - timedelta(days=30)

    def populate():
        for i in range(80):
            occupied = (i // 4 + i % 4) % 2
            store.append({
                "timestamp": (start + timedelta(hours=6*i)).isoformat(),
                feature: "on" if occupied else "off",
                "target_temperature": 18 + 4 * occupied,
            })

    await hass.async_add_executor_job(populate)
    model = MLCore(hass, path, str(tmp_path / "model.joblib"), feature_names=[feature])
    assert await model.async_train_model()
    assert model.quality["strategy"] == "context"
    entry = SimpleNamespace(
        entry_id="simulated", title="Simulated", runtime_data=SimpleNamespace(
            sensor_entities=["binary_sensor.occupied"], data_collector=Mock(), ml_core=model,
        ),
    )
    thermostat = LearningThermostat(
        entry, "climate.target", timedelta(minutes=60), UnitOfTemperature.CELSIUS,
    )
    thermostat.hass = hass
    thermostat.async_write_ha_state = Mock()
    thermostat._async_set_target_climate_temp = AsyncMock()
    hass.states.async_set("climate.target", HVACMode.HEAT, {"temperature": 20.0})
    thermostat._update_target_state(hass.states.get("climate.target"))
    yield thermostat
    if thermostat._prediction_task:
        thermostat._prediction_task()


async def test_occupancy_changes_and_missing_sensor(simulated_thermostat, hass):
    thermostat = simulated_thermostat
    hass.states.async_set("binary_sensor.occupied", "on")
    await thermostat._async_prediction_loop()
    occupied = thermostat.extra_state_attributes["recommended_temperature"]
    assert occupied >= 21
    assert thermostat.target_temperature == 20
    thermostat._async_set_target_climate_temp.assert_not_awaited()

    hass.states.async_set("binary_sensor.occupied", "off")
    await thermostat._async_prediction_loop()
    empty = thermostat.extra_state_attributes["recommended_temperature"]
    assert empty <= 19
    assert occupied - empty >= 2

    thermostat._attr_preset_mode = PRESET_CONTROLLING
    hass.states.async_set("binary_sensor.occupied", "unavailable")
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] is None
    thermostat._async_set_target_climate_temp.assert_not_awaited()

    hass.states.async_set("binary_sensor.occupied", "on")
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_awaited_once()
    assert thermostat._async_set_target_climate_temp.call_args.args[0] >= 21


async def test_external_override_during_inference(simulated_thermostat, hass):
    thermostat = simulated_thermostat
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    hass.states.async_set("binary_sensor.occupied", "on")
    started, resume = asyncio.Event(), asyncio.Event()
    predict = thermostat._ml_core.async_predict_temperature

    async def delayed(sensor_data):
        started.set()
        await resume.wait()
        return await predict(sensor_data)

    thermostat._ml_core.async_predict_temperature = delayed
    task = asyncio.create_task(thermostat._async_prediction_loop())
    await started.wait()
    old = hass.states.get("climate.target")
    hass.states.async_set("climate.target", HVACMode.HEAT, {"temperature": 19.0})
    thermostat._async_target_climate_state_listener(Event(
        "state_changed", {"old_state": old, "new_state": hass.states.get("climate.target")},
        context=Context(),
    ))
    resume.set()
    await task
    thermostat._async_set_target_climate_temp.assert_not_awaited()
    assert thermostat.target_temperature == 19
    assert thermostat.extra_state_attributes["is_override_active"]


async def test_underlying_off_still_allows_shadow_only(simulated_thermostat, hass):
    thermostat = simulated_thermostat
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    hass.states.async_set("binary_sensor.occupied", "on")
    hass.states.async_set("climate.target", HVACMode.OFF, {"temperature": 20.0})
    thermostat._update_target_state(hass.states.get("climate.target"))
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] is not None
    thermostat._async_set_target_climate_temp.assert_not_awaited()
