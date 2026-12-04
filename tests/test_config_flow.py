"""Test the Learning Thermostat config flow."""
import pytest
from voluptuous import Undefined
from homeassistant.components.climate import ClimateEntityFeature
from homeassistant.helpers import entity_registry as er
from homeassistant import config_entries, data_entry_flow
from homeassistant.core import HomeAssistant
from custom_components.learning_thermostat.const import DOMAIN
from pytest_homeassistant.common import MockConfigEntry

async def test_config_flow_full_path(hass: HomeAssistant) -> None:
    """Test the full config flow path including advanced options."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] == data_entry_flow.FlowResultType.FORM
    assert result["step_id"] == "user"

    hass.states.async_set("climate.living_room", "heat", {"supported_features": 1})
    # Fill basic options and check advanced
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            "target_climate_entity": "climate.living_room",
            "name": "My Thermostat",
            "advanced_options": True,
        },
    )
    assert result["type"] == data_entry_flow.FlowResultType.FORM
    assert result["step_id"] == "advanced"

    # Fill advanced options
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            "areas": ["living_room"],
            "include_entities": ["sensor.outside_temp"],
            "override_duration": 30,
        },
    )
    assert result["type"] == data_entry_flow.FlowResultType.CREATE_ENTRY
    assert result["title"] == "My Thermostat"
    assert result["data"]["target_climate_entity"] == "climate.living_room"
    assert result["data"]["name"] == "My Thermostat"
    assert result["data"]["areas"] == ["living_room"]
    assert result["data"]["include_entities"] == ["sensor.outside_temp"]
    assert result["data"]["override_duration"] == 30

    # Ensure internal flag is not persisted to the config entry data
    assert "advanced_options" not in result["data"]

async def test_config_flow_simple_path_with_existing_entity(hass: HomeAssistant) -> None:
    """Test the simple config flow path when the target entity exists."""
    hass.states.async_set(
        "climate.living_room",
        "heat",
        {"friendly_name": "Living Room", "supported_features": 1},
    )

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    # Fill basic options WITHOUT advanced
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            "target_climate_entity": "climate.living_room",
            "advanced_options": False,
        },
    )

    assert result["type"] == data_entry_flow.FlowResultType.CREATE_ENTRY
    assert result["title"] == "Learning Living Room"
    assert result["data"]["target_climate_entity"] == "climate.living_room"
    assert result["data"]["name"] == "Learning Living Room"

async def test_config_flow_simple_path_without_entity(hass: HomeAssistant) -> None:
    """Test the simple config flow path when the target entity does not exist."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    # Fill basic options WITHOUT advanced
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            "target_climate_entity": "climate.living_room",
            "advanced_options": False,
        },
    )

    assert result["type"] == data_entry_flow.FlowResultType.FORM
    assert result["errors"] == {"target_climate_entity": "target_unavailable"}

async def test_config_flow_duplicate_abort(hass: HomeAssistant) -> None:
    """Test that the config flow aborts if the climate entity is already configured."""
    # Setup an existing entry
    config_entry = MockConfigEntry(
        domain=DOMAIN,
        data={"target_climate_entity": "climate.living_room"},
        unique_id="learning_thermostat:climate.living_room",
    )
    config_entry.add_to_hass(hass)

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )

    # Try to configure the same entity
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {
            "target_climate_entity": "climate.living_room",
            "advanced_options": False,
        },
    )

    assert result["type"] == data_entry_flow.FlowResultType.ABORT
    assert result["reason"] == "already_configured"

async def test_options_flow(hass: HomeAssistant) -> None:
    """Test the options flow and merging of data/options."""
    config_entry = MockConfigEntry(
        domain=DOMAIN,
        title="My Thermostat",
        data={
            "target_climate_entity": "climate.living_room",
            "name": "My Thermostat",
            "override_duration": 60,
            "areas": ["living_room"],
            "include_entities": ["sensor.living_room_temperature"],
        },
        options={
            # Options should override data where both provide a value
            "target_climate_entity": "climate.bedroom",
            "override_duration": 90,
        },
        entry_id="test_entry",
    )
    config_entry.add_to_hass(hass)

    # Start the options flow
    result = await hass.config_entries.options.async_init(config_entry.entry_id)

    assert result["type"] == data_entry_flow.FlowResultType.FORM
    assert result["step_id"] == "init"

    # The form defaults should reflect the merged data/options
    data_schema = result["data_schema"].schema

    # Extract keys from the schema to check defaults
    def get_default(schema_dict, key_name):
        for key in schema_dict:
            if key == key_name or (hasattr(key, "schema") and key.schema == key_name):
                default = key.default
                if default is Undefined:
                    return None
                if callable(default):
                    return default()
                return default
        return None

    assert get_default(data_schema, "target_climate_entity") == "climate.bedroom"
    assert get_default(data_schema, "override_duration") == 90
    assert get_default(data_schema, "name") == "My Thermostat"
    assert get_default(data_schema, "areas") == ["living_room"]
    assert get_default(data_schema, "include_entities") == ["sensor.living_room_temperature"]

    # Submit the form with a new name and ensure title is updated
    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        user_input={
            "target_climate_entity": "climate.bedroom",
            "name": "New Name",
            "override_duration": 120,
            "areas": ["living_room"],
            "include_entities": ["sensor.living_room_temperature"],
        },
    )

    assert result["type"] == data_entry_flow.FlowResultType.CREATE_ENTRY
    assert result["data"] == {
        "target_climate_entity": "climate.bedroom",
        "name": "New Name",
        "override_duration": 120,
        "areas": ["living_room"],
        "include_entities": ["sensor.living_room_temperature"],
    }

    # Verify the config entry title was updated
    assert config_entry.title == "New Name"

async def test_config_flow_schema_no_default_none(hass: HomeAssistant) -> None:
    """Test that the config flow schema does not contain default=None."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] == data_entry_flow.FlowResultType.FORM
    assert result["step_id"] == "user"

    data_schema = result["data_schema"].schema
    for key in data_schema:
        if hasattr(key, "schema") and key.schema == "target_climate_entity":
            # Ensure no default is set when it's not provided
            # vol.Undefined is a class, but instances of it are used as defaults
            assert isinstance(key.default, Undefined) or key.default == Undefined or str(key.default) == "..."


@pytest.mark.parametrize(
    ("features", "expected"),
    [(ClimateEntityFeature.TARGET_TEMPERATURE_RANGE, "unsupported_target"), (0, "unsupported_target")],
)
async def test_unsupported_target(hass, features, expected):
    hass.states.async_set("climate.range_only", "heat_cool", {"supported_features": int(features)})
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result = await hass.config_entries.flow.async_configure(result["flow_id"], {"target_climate_entity": "climate.range_only"})
    assert result["errors"] == {"target_climate_entity": expected}


async def test_recursive_target(hass):
    registry = er.async_get(hass)
    entity = registry.async_get_or_create("climate", DOMAIN, "proxy")
    hass.states.async_set(entity.entity_id, "auto", {"supported_features": 1})
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": config_entries.SOURCE_USER})
    result = await hass.config_entries.flow.async_configure(result["flow_id"], {"target_climate_entity": entity.entity_id})
    assert result["errors"] == {"target_climate_entity": "recursive_target"}


async def test_options_cannot_retarget(hass, mock_config_entry):
    mock_config_entry.add_to_hass(hass)
    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"target_climate_entity": "climate.other", "override_duration": 60}
    )
    assert result["errors"] == {"target_climate_entity": "target_changed"}
    assert not mock_config_entry.options


async def test_optional_comfort_sensor_can_be_removed(hass, mock_config_entry):
    mock_config_entry.add_to_hass(hass)
    hass.config_entries.async_update_entry(
        mock_config_entry, data={**mock_config_entry.data, "comfort_occupancy_entity": "binary_sensor.room"},
    )
    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"target_climate_entity": "climate.test_climate", "override_duration": 60}
    )
    assert result["type"] == data_entry_flow.FlowResultType.CREATE_ENTRY
    assert result["data"]["comfort_occupancy_entity"] is None
    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"target_climate_entity": "climate.test_climate", "override_duration": 60}
    )
    assert result["type"] == data_entry_flow.FlowResultType.CREATE_ENTRY
    assert result["data"]["comfort_occupancy_entity"] is None
