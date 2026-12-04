"""Check that control is opt-in and stale predictions cannot be applied."""

import asyncio
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from homeassistant.components.climate import HVACMode
from homeassistant.const import UnitOfTemperature

from custom_components.learning_thermostat.climate import (
    LearningThermostat, PRESET_CONTROLLING, PRESET_LEARNING,
)


@pytest.fixture
def thermostat(hass):
    ml = Mock(is_trained=True, async_predict_temperature=AsyncMock(return_value=22.0))
    entry = SimpleNamespace(
        entry_id="test", title="Test", runtime_data=SimpleNamespace(
            sensor_entities=[], data_collector=Mock(), ml_core=ml,
        ),
    )
    entity = LearningThermostat(entry, "climate.target", timedelta(minutes=60), UnitOfTemperature.CELSIUS)
    entity.hass = hass
    hass.states.async_set("climate.target", "heat", {"temperature": 20.0})
    entity._attr_available = True
    entity.async_write_ha_state = Mock()
    entity._async_set_target_climate_temp = AsyncMock()
    entity._update_target_state(hass.states.get("climate.target"))
    yield entity
    if entity._prediction_task is not None:
        entity._prediction_task()
        entity._prediction_task = None


async def test_learning_only_never_writes(thermostat):
    assert thermostat.preset_mode == PRESET_LEARNING
    await thermostat._async_prediction_loop()
    thermostat._ml_core.async_predict_temperature.assert_awaited_once()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22.0
    assert thermostat.target_temperature == 20.0
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_control_requires_explicit_preset(thermostat):
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_awaited_once()


@pytest.mark.parametrize("disable", ["learning", "off"])
async def test_in_flight_prediction_discarded(thermostat, disable):
    started = asyncio.Event()
    release = asyncio.Event()

    async def predict(_):
        started.set()
        await release.wait()
        return 22.0

    thermostat._attr_preset_mode = PRESET_CONTROLLING
    thermostat._ml_core.async_predict_temperature.side_effect = predict
    task = asyncio.create_task(thermostat._async_prediction_loop())
    await started.wait()
    if disable == "learning":
        await thermostat.async_set_preset_mode(PRESET_LEARNING)
    else:
        await thermostat.async_set_hvac_mode(HVACMode.OFF)
    release.set()
    await task
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_underlying_off_prevents_control(thermostat, hass):
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    hass.states.async_set("climate.target", "off", {"temperature": 20.0})
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_external_change_suspends_control(thermostat, hass):
    from homeassistant.core import Context, Event, State

    thermostat._attr_preset_mode = PRESET_CONTROLLING
    thermostat._async_target_climate_state_listener(Event(
        "state_changed",
        {"old_state": State("climate.target", "heat", {"temperature": 20}),
         "new_state": State("climate.target", "heat", {"temperature": 21})},
        context=Context(),
    ))
    assert thermostat._is_override_active
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_prediction_echo_does_not_suspend_control(thermostat):
    from homeassistant.core import Context, Event, State

    thermostat._attr_preset_mode = PRESET_CONTROLLING
    await thermostat._async_prediction_loop()
    context = thermostat._async_set_target_climate_temp.call_args.kwargs["context"]
    thermostat._async_target_climate_state_listener(Event(
        "state_changed",
        {"old_state": State("climate.target", "heat", {"temperature": 20}),
         "new_state": State("climate.target", "heat", {"temperature": 22})},
        context=Context(parent_id=context.id),
    ))
    assert not thermostat._is_override_active


async def test_automatic_cooldown(thermostat):
    from homeassistant.util import dt as dt_util
    from datetime import timedelta

    thermostat._attr_preset_mode = PRESET_CONTROLLING
    await thermostat._async_prediction_loop()
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_awaited_once()
    thermostat._last_automatic_attempt = dt_util.utcnow() - timedelta(minutes=31)
    await thermostat._async_prediction_loop()
    assert thermostat._async_set_target_climate_temp.await_count == 2


async def test_small_prediction_does_not_issue_command(thermostat):
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    thermostat._ml_core.async_predict_temperature.return_value = 20.1
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_automatic_command_does_not_fabricate_target_state(thermostat):
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    await thermostat._async_prediction_loop()
    thermostat._async_set_target_climate_temp.assert_awaited_once()
    assert thermostat.target_temperature == 20.0


async def test_shadow_clears_unavailable_prediction(thermostat):
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    thermostat._ml_core.async_predict_temperature.return_value = None
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] is None
    assert thermostat.extra_state_attributes["recommendation_status"] == "insufficient_context"


async def test_shadow_off_clears_recommendation(thermostat):
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    await thermostat.async_set_hvac_mode(HVACMode.OFF)
    assert thermostat.extra_state_attributes["recommended_temperature"] is None
    assert thermostat.extra_state_attributes["recommendation_status"] == "off"


async def test_shadow_recommends_during_override(thermostat):
    from homeassistant.util import dt as dt_util
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    thermostat._is_override_active = True
    thermostat._override_end_time = dt_util.now() + timedelta(minutes=30)
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    thermostat._async_set_target_climate_temp.assert_not_awaited()


async def test_shadow_refresh_exception_clears_advice(thermostat):
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    thermostat._ml_core.async_predict_temperature.side_effect = RuntimeError("prediction failed")
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] is None
    assert thermostat.extra_state_attributes["recommendation_status"] == "prediction_failed"


async def test_write_failure_preserves_valid_advice(thermostat):
    thermostat._attr_preset_mode = PRESET_CONTROLLING
    thermostat._async_set_target_climate_temp.side_effect = ValueError("target rejected command")
    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    assert thermostat.extra_state_attributes["recommendation_status"] == "available"


async def test_external_change_invalidates_existing_advice(thermostat):
    from homeassistant.core import Context, Event, State

    await thermostat._async_prediction_loop()
    assert thermostat.extra_state_attributes["recommended_temperature"] == 22
    thermostat._async_target_climate_state_listener(Event(
        "state_changed",
        {"old_state": State("climate.target", "heat", {"temperature": 20}),
         "new_state": State("climate.target", "heat", {"temperature": 19})},
        context=Context(),
    ))
    assert thermostat.extra_state_attributes["recommended_temperature"] is None
    assert thermostat.extra_state_attributes["recommendation_status"] == "pending"
