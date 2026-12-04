"""Data collector for the Learning Thermostat integration."""
import logging
import csv
import math
from collections import deque
from collections.abc import Callable

from .storage import TrainingStore

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Context, HomeAssistant, callback
from homeassistant.util import dt as dt_util
from homeassistant.helpers.event import async_track_state_change_event

from .utils import changed_setpoint, is_direct_user_action, sanitize_entity_id_for_feature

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
        self._store = TrainingStore(storage_path, self._feature_names, metadata_fields=["observation_source"])
        self._unsubscribe = None
        self._data_points_collected = 0
        self.storage_available = False
        self.learning_enabled = False
        self._explicit_contexts: deque[str] = deque(maxlen=128)

    async def async_setup(self) -> None:
        """Set up the data collector and listeners."""
        _LOGGER.info("Setting up Data Collector for %s", self._climate_entity_id)

        try:
            await self.hass.async_add_executor_job(self._store.initialise)
        except (OSError, ValueError, csv.Error):
            _LOGGER.exception("Training storage unavailable; learning will retry on the next explicit preference")
        else:
            self.storage_available = True

        self._unsubscribe = async_track_state_change_event(
            self.hass, [self._climate_entity_id], self._async_handle_initial_learning_state_change
        )

    @callback
    def _async_handle_initial_learning_state_change(self, event):
        """Handle state changes for the target climate entity during the initial learning phase."""
        old_state = event.data.get("old_state")
        new_state = event.data.get("new_state")

        temperature = changed_setpoint(old_state, new_state)
        if (
            self.learning_enabled
            and temperature is not None
            and is_direct_user_action(event.context)
            and event.context.id not in self._explicit_contexts
        ):
            row = self._snapshot(temperature)
            self._entry.async_create_background_task(
                self.hass, self._async_save_row(row), "collect_data_point"
            )

    @callback
    def _snapshot(self, target_temperature: float) -> dict[str, str | float]:
        """Capture sensor states immediately on the event loop."""
        row: dict[str, str | float] = {"timestamp": dt_util.utcnow().isoformat()}
        for entity_id, feature in zip(self._sensor_entity_ids, self._feature_names, strict=True):
            state = self.hass.states.get(entity_id)
            row[feature] = state.state if state else "unknown"
        row["target_temperature"] = target_temperature
        row["observation_source"] = "direct"
        return row

    @callback
    def capture_user_request(self, temperature: float, context: Context) -> dict[str, str | float]:
        """Capture explicit preference and avoid duplicate echoed training labels."""
        self._explicit_contexts.append(context.id)
        return self._snapshot(temperature)

    @callback
    def save_user_request(self, row: dict[str, str | float]) -> None:
        """Persist an explicit user preference after a successful service call."""
        self._entry.async_create_background_task(
            self.hass, self._async_save_row(row), "collect_user_request"
        )

    async def async_collect_data_point(self, target_temperature: float) -> None:
        """Collect and persist a validated observation."""
        try:
            target_temperature = float(target_temperature)
        except (TypeError, ValueError):
            return
        if not math.isfinite(target_temperature):
            return
        await self._async_save_row(self._snapshot(target_temperature))

    async def _async_save_row(self, data_row: dict[str, str | float]) -> None:
        """Persist a captured observation and count successful writes only."""
        try:
            await self.hass.async_add_executor_job(self._store.append, data_row)
        except (OSError, ValueError, csv.Error):
            self.storage_available = False
            _LOGGER.exception("Unable to save thermostat training data")
            return

        recovered = not self.storage_available
        self.storage_available = True

        self._data_points_collected += 1
        if self._on_data_collected and (recovered or self._data_points_collected % 10 == 0):
            self._on_data_collected()

    def stop(self) -> None:
        """Stop the data collector."""
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
