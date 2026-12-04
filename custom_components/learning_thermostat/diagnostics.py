"""Privacy-preserving diagnostics for Learning Thermostat."""

from typing import Any

from homeassistant.core import HomeAssistant

from . import LearningThermostatConfigEntry
from .utils import get_entry_config


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: LearningThermostatConfigEntry
) -> dict[str, Any]:
    """Return aggregate health only; omit identifiers, readings and preferences."""
    config = get_entry_config(entry)
    runtime = entry.runtime_data
    return {
        "configured_area_count": len(config.get("areas", [])),
        "configured_sensor_count": len(runtime.sensor_entities),
        "model_trained": runtime.ml_core.is_trained,
        "model_quality": runtime.ml_core.quality,
        "learning_enabled": runtime.data_collector.learning_enabled,
        "training_storage_available": runtime.data_collector.storage_available,
    }
