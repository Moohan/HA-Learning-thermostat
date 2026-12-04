"""Test target availability and recovery."""

from homeassistant.const import STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant
from pytest_homeassistant.common import MockConfigEntry


async def test_target_availability(
    hass: HomeAssistant, mock_config_entry: MockConfigEntry
) -> None:
    """The learning proxy follows availability of the underlying thermostat."""
    mock_config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_id = "climate.learning_thermostat"
    assert hass.states.get(entity_id).state != STATE_UNAVAILABLE

    hass.states.async_set("climate.test_climate", STATE_UNAVAILABLE)
    await hass.async_block_till_done()
    assert hass.states.get(entity_id).state == STATE_UNAVAILABLE

    hass.states.async_set(
        "climate.test_climate", "heat", {"current_temperature": 19.5, "temperature": 20.0}
    )
    await hass.async_block_till_done()
    state = hass.states.get(entity_id)
    assert state.state != STATE_UNAVAILABLE
    assert state.attributes["current_temperature"] == 19.5

    hass.states.async_remove("climate.test_climate")
    await hass.async_block_till_done()
    assert hass.states.get(entity_id).state == STATE_UNAVAILABLE
