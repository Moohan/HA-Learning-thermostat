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
    entity._attr_available = True
    entity.async_write_ha_state = Mock()
    entity._async_set_target_climate_temp = AsyncMock()
    return entity


async def test_learning_only_never_writes(thermostat):
    assert thermostat.preset_mode == PRESET_LEARNING
    await thermostat._async_prediction_loop()
    thermostat._ml_core.async_predict_temperature.assert_not_awaited()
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
