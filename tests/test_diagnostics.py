"""Ensure diagnostics never reveal entity names or learned temperatures."""

from custom_components.learning_thermostat.diagnostics import async_get_config_entry_diagnostics


async def test_diagnostics(hass, mock_config_entry):
    mock_config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    result = await async_get_config_entry_diagnostics(hass, mock_config_entry)
    assert result == {
        "configured_area_count": 0,
        "configured_sensor_count": 0,
        "model_trained": False,
        "model_quality": {"status": "collecting_data", "selected_context_feature_count": 0, "screened_context_feature_count": 0},
        "learning_enabled": True,
        "training_storage_available": True,
    }
