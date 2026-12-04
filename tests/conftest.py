"""Fixtures for the Learning Thermostat integration tests."""
import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.learning_thermostat.const import DOMAIN


@pytest.fixture
def hass_config_dir(hass_tmp_config_dir):
    """Use an isolated writable Home Assistant configuration directory."""
    return hass_tmp_config_dir


@pytest.fixture
def mock_config_entry() -> MockConfigEntry:
    """Return the default mocked config entry."""
    return MockConfigEntry(
        domain=DOMAIN,
        data={
            "target_climate_entity": "climate.test_climate",
            "areas": [],
            "include_entities": [],
            "name": "Learning Thermostat",
            "override_duration": 60,
        },
        title="Learning Thermostat",
        unique_id="mock_unique_id",
    )
