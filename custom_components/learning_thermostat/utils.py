"""Utility functions for the Learning Thermostat integration."""
from typing import Any
from homeassistant.config_entries import ConfigEntry
from homeassistant.components.climate import ClimateEntityFeature
from homeassistant.const import ATTR_SUPPORTED_FEATURES, STATE_UNKNOWN, STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er

from .const import DOMAIN

def sanitize_entity_id_for_feature(entity_id: str) -> str:
    """
    Sanitize an entity ID to be used as a feature name.
    Replaces '.' with '_' to avoid issues with data formats.
    """
    return entity_id.replace(".", "_")

def get_entry_config(entry: ConfigEntry) -> dict[str, Any]:
    """Get the merged configuration from a config entry."""
    return {**entry.data, **entry.options}


@callback
def target_error(
    hass: HomeAssistant, target: str, *, entry: ConfigEntry | None = None,
    require_available: bool = True,
) -> str | None:
    """Reject duplicate, recursive or incompatible targets."""
    if not target.startswith("climate."):
        return "invalid_target"
    registry_entry = er.async_get(hass).async_get(target)
    if registry_entry is not None and registry_entry.platform == DOMAIN:
        return "recursive_target"
    for other in hass.config_entries.async_entries(DOMAIN):
        if other is not entry and get_entry_config(other).get("target_climate_entity") == target:
            return "already_configured"
    state = hass.states.get(target)
    if state is None or state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
        return "target_unavailable" if require_available else None
    features = state.attributes.get(ATTR_SUPPORTED_FEATURES)
    if features is not None and not features & ClimateEntityFeature.TARGET_TEMPERATURE:
        return "unsupported_target"
    if require_available and features is None:
        return "unsupported_target"
    return None
