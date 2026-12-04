"""The Learning Thermostat custom component."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from homeassistant.core import HomeAssistant, callback
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.exceptions import ConfigEntryError
from homeassistant.helpers.device_registry import async_get as async_get_device_registry
from homeassistant.helpers.entity_registry import async_get as async_get_entity_registry

from .data_collector import DataCollector
from .ml_core import MLCore
from .utils import get_entry_config, sanitize_entity_id_for_feature, target_error

@dataclass
class LearningThermostatData:
    """Data for the Learning Thermostat integration."""
    data_collector: DataCollector
    ml_core: MLCore
    sensor_entities: list[str]


type LearningThermostatConfigEntry = ConfigEntry[LearningThermostatData]

_LOGGER = logging.getLogger(__name__)

PLATFORMS = [Platform.CLIMATE]


async def async_setup_entry(hass: HomeAssistant, entry: LearningThermostatConfigEntry) -> bool:
    """Set up Learning Thermostat from a config entry."""
    _LOGGER.info("Setting up Learning Thermostat entry: %s", entry.title)

    # Merged configuration
    config = get_entry_config(entry)
    error = target_error(hass, config["target_climate_entity"], entry=entry, require_available=False)
    if error:
        raise ConfigEntryError(f"Invalid target thermostat: {error}")

    # --- Find all sensor entities from the selected areas ---
    entity_registry = async_get_entity_registry(hass)
    device_registry = async_get_device_registry(hass)
    
    sensor_entities = set(config.get("include_entities", []))
    comfort_occupancy_entity = config.get("comfort_occupancy_entity")
    if comfort_occupancy_entity:
        sensor_entities.add(comfort_occupancy_entity)
    area_ids = config.get("areas", [])

    for area_id in area_ids:
        devices_in_area = [
            device.id
            for device in device_registry.devices.values()
            if device.area_id == area_id
        ]
        for entity in entity_registry.entities.values():
            if (
                (entity.device_id in devices_in_area or entity.area_id == area_id)
                and entity.domain in ["sensor", "binary_sensor"]
            ):
                sensor_entities.add(entity.entity_id)

    sensor_entities = sorted(sensor_entities)
    _LOGGER.info("Monitoring sensors: %s", sensor_entities)

    # --- Initialize ML Core and Data Collector ---
    data_path = hass.config.path(f"learning_thermostat_{entry.entry_id}.csv")
    model_path = hass.config.path(f"learning_thermostat_{entry.entry_id}.joblib")

    ml_core = MLCore(
        hass, data_path, model_path,
        feature_names=[sanitize_entity_id_for_feature(eid) for eid in sensor_entities],
        include_sustained=bool(comfort_occupancy_entity),
    )

    @callback
    def _model_retrain_callback():
        """Retrain the model in the background."""
        entry.async_create_background_task(
            hass, ml_core.async_train_model(), "ml_retraining"
        )

    data_collector = DataCollector(
        hass,
        config["target_climate_entity"],
        sensor_entities,
        data_path,
        on_data_collected=_model_retrain_callback,
        entry=entry,
        comfort_occupancy_entity=comfort_occupancy_entity,
    )
    await data_collector.async_setup()
    entry.async_on_unload(data_collector.stop)
    if data_collector.storage_available:
        await ml_core.async_initialize()

    entry.runtime_data = LearningThermostatData(
        data_collector=data_collector,
        ml_core=ml_core,
        sensor_entities=sensor_entities,
    )

    # --- Set up the climate platform ---
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    if data_collector.storage_available:
        entry.async_create_background_task(hass, ml_core.async_train_model(), "ml_training")

    # Add update listener
    entry.async_on_unload(entry.add_update_listener(async_update_listener))

    return True


async def async_update_listener(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Handle options update."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: LearningThermostatConfigEntry) -> bool:
    """Unload a config entry."""
    _LOGGER.info("Unloading Learning Thermostat entry: %s", entry.title)

    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
