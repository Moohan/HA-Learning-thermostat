"""Data collector for the Learning Thermostat integration."""
import logging
import csv
import math
from collections.abc import Callable

from .storage import TrainingStore

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, callback
from homeassistant.util import dt as dt_util
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.const import ATTR_TEMPERATURE, STATE_UNAVAILABLE, STATE_UNKNOWN

from .utils import sanitize_entity_id_for_feature

_LOGGER = logging.getLogger(__name__)


class DataCollector:
    """Manages the collection of training data."""

    def __init__(
        self,
        hass: HomeAssistant,
        climate_entity_id: str,
        sensor_entity_ids: list[str],
        storage_path: str,
        on_data_collected: Callable[[], None] | None = None,
        *,
        entry: ConfigEntry,
    ) -> None:
        """Initialize the data collector."""
        self.hass = hass
        self._entry = entry
        self._climate_entity_id = climate_entity_id
        self._sensor_entity_ids = sensor_entity_ids
        self._on_data_collected = on_data_collected

        self._feature_names = [
            sanitize_entity_id_for_feature(eid) for eid in self._sensor_entity_ids
        ]
        self._store = TrainingStore(storage_path, self._feature_names)
        self._unsubscribe = None
        self._data_points_collected = 0
        self.learning_enabled = False

    async def async_setup(self) -> None:
        """Set up the data collector and listeners."""
        _LOGGER.info("Setting up Data Collector for %s", self._climate_entity_id)

        await self.hass.async_add_executor_job(self._store.initialise)

        self._unsubscribe = async_track_state_change_event(
            self.hass, [self._climate_entity_id], self._async_handle_initial_learning_state_change
        )

    @callback
    def _async_handle_initial_learning_state_change(self, event):
        """Handle state changes for the target climate entity during the initial learning phase."""
        old_state = event.data.get("old_state")
        new_state = event.data.get("new_state")

        if old_state is None or new_state is None:
            return

        old_temp = old_state.attributes.get(ATTR_TEMPERATURE)
        new_temp = new_state.attributes.get(ATTR_TEMPERATURE)

        if (
            self.learning_enabled
            and old_temp != new_temp
            and new_state.state not in (STATE_UNKNOWN, STATE_UNAVAILABLE)
            and new_temp is not None
            and event.context.user_id is not None
        ):
            _LOGGER.info(
                "Initial learning: Target temp for %s changed to %s. Collecting data.",
                self._climate_entity_id,
                new_temp,
            )
            self._entry.async_create_background_task(
                self.hass, self.async_collect_data_point(new_temp), "collect_data_point"
            )

    async def async_collect_data_point(self, target_temperature: float) -> None:
        """Public method to collect and store a single data point from all sensors."""
        try:
            target_temperature = float(target_temperature)
        except (TypeError, ValueError):
            return
        if not math.isfinite(target_temperature):
            return
        data_row: dict[str, str | float] = {"timestamp": dt_util.utcnow().isoformat()}

        for i, entity_id in enumerate(self._sensor_entity_ids):
            state = self.hass.states.get(entity_id)
            feature_name = self._feature_names[i]
            data_row[feature_name] = state.state if state else "unknown"

        data_row["target_temperature"] = target_temperature

        try:
            await self.hass.async_add_executor_job(self._store.append, data_row)
        except (OSError, ValueError, csv.Error):
            _LOGGER.exception("Unable to save thermostat training data")
            return

        self._data_points_collected += 1
        if self._on_data_collected and self._data_points_collected % 10 == 0:
            self._on_data_collected()

    def stop(self) -> None:
        """Stop the data collector."""
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
