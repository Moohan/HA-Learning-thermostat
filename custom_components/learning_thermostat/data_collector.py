"""Data collector for the Learning Thermostat integration."""
import logging
import csv
import math
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta
from dataclasses import dataclass

from .storage import TrainingStore

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Context, HomeAssistant, callback
from homeassistant.const import ATTR_TEMPERATURE, STATE_ON, STATE_UNKNOWN, STATE_UNAVAILABLE, UnitOfTemperature
from homeassistant.util import dt as dt_util
from homeassistant.helpers.event import async_call_later, async_track_state_change_event

from .utils import changed_setpoint, is_direct_user_action, sanitize_entity_id_for_feature

_LOGGER = logging.getLogger(__name__)
SUSTAINED_PERIOD = timedelta(hours=1)


@dataclass(frozen=True)
class UserPreferenceRequest:
    """Explicit preference captured before awaiting the target service."""

    row: dict[str, str | float]
    revision: int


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
        comfort_occupancy_entity: str | None = None,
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
        self._learning_enabled = False
        self._sustained_learning_enabled = False
        self._comfort_occupancy_entity = comfort_occupancy_entity
        self._occupancy_unsubscribe: Callable[[], None] | None = None
        self._sustained_cancel: Callable[[], None] | None = None
        self._sustained_revision = 0
        self._pending_request: tuple[str, float, int] | None = None
        self._comfort_tolerance = 0.9 if hass.config.units.temperature_unit == UnitOfTemperature.FAHRENHEIT else 0.5
        self._explicit_contexts: deque[str] = deque(maxlen=128)

    @property
    def learning_enabled(self) -> bool:
        """Whether direct preference collection is enabled."""
        return self._learning_enabled

    @learning_enabled.setter
    def learning_enabled(self, enabled: bool) -> None:
        self._learning_enabled = enabled
        if not enabled:
            self._cancel_sustained()

    @property
    def sustained_learning_enabled(self) -> bool:
        """Whether weak evidence may be collected in learning-only mode."""
        return self._sustained_learning_enabled and self._comfort_occupancy_entity is not None

    @sustained_learning_enabled.setter
    def sustained_learning_enabled(self, enabled: bool) -> None:
        self._sustained_learning_enabled = enabled
        if not enabled:
            self._cancel_sustained()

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
        if self._comfort_occupancy_entity:
            self._occupancy_unsubscribe = async_track_state_change_event(
                self.hass, [self._comfort_occupancy_entity], self._async_occupancy_changed
            )

    @callback
    def _async_handle_initial_learning_state_change(self, event):
        """Handle state changes for the target climate entity during the initial learning phase."""
        old_state = event.data.get("old_state")
        new_state = event.data.get("new_state")

        pending = self._pending_request
        expected_echo = (
            pending is not None
            and old_state is not None and new_state is not None
            and old_state.state == new_state.state
            and new_state.attributes.get(ATTR_TEMPERATURE) == pending[1]
            and pending[0] in (event.context.id, event.context.parent_id)
            and pending[2] == self._sustained_revision
        )
        if not expected_echo and (
            old_state is None or new_state is None
            or old_state.state != new_state.state
            or old_state.attributes.get(ATTR_TEMPERATURE) != new_state.attributes.get(ATTR_TEMPERATURE)
        ):
            self._cancel_sustained()

        temperature = changed_setpoint(old_state, new_state)
        if (
            self.learning_enabled
            and temperature is not None
            and is_direct_user_action(event.context)
            and event.context.id not in self._explicit_contexts
        ):
            row = self._snapshot(temperature)
            self._entry.async_create_background_task(
                self.hass, self._async_save_row(row, self._sustained_revision), "collect_data_point"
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
    def capture_user_request(self, temperature: float, context: Context) -> UserPreferenceRequest:
        """Capture explicit preference and avoid duplicate echoed training labels."""
        self._explicit_contexts.append(context.id)
        self._cancel_sustained()
        self._pending_request = (context.id, temperature, self._sustained_revision)
        return UserPreferenceRequest(self._snapshot(temperature), self._sustained_revision)

    @callback
    def save_user_request(self, request: UserPreferenceRequest) -> None:
        """Persist an explicit user preference after a successful service call."""
        self._entry.async_create_background_task(
            self.hass, self._async_save_row(request.row, request.revision), "collect_user_request"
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

    async def _async_save_row(
        self, data_row: dict[str, str | float], sustained_revision: int | None = None,
    ) -> None:
        """Persist a captured observation and count successful writes only."""
        try:
            await self.hass.async_add_executor_job(self._store.append, data_row)
        except (OSError, ValueError, csv.Error):
            self.storage_available = False
            _LOGGER.exception("Unable to save thermostat training data")
            return

        recovered = not self.storage_available
        self.storage_available = True

        if sustained_revision is not None and sustained_revision == self._sustained_revision:
            self._start_sustained(float(data_row["target_temperature"]))

        self._data_points_collected += 1
        if self._on_data_collected and (recovered or self._data_points_collected % 10 == 0):
            self._on_data_collected()

    @callback
    def _cancel_sustained(self) -> None:
        """Invalidate any outstanding weak observation."""
        self._sustained_revision += 1
        self._pending_request = None
        if self._sustained_cancel:
            self._sustained_cancel()
            self._sustained_cancel = None

    @callback
    def _async_occupancy_changed(self, event) -> None:
        """Cancel if occupancy is no longer confirmed, even briefly."""
        state = event.data.get("new_state")
        if state is None or state.state != STATE_ON:
            self._cancel_sustained()

    def _sustained_conditions(self, temperature: float, *, settled: bool = False) -> bool:
        """Require explicit opt-in, learning-only, occupancy and the same active setpoint."""
        if not self.learning_enabled or not self.sustained_learning_enabled:
            return False
        if self._comfort_occupancy_entity is None:
            return False
        occupancy = self.hass.states.get(self._comfort_occupancy_entity)
        target = self.hass.states.get(self._climate_entity_id)
        if (
            occupancy is None or occupancy.state != STATE_ON
            or target is None or target.state in ("off", STATE_UNKNOWN, STATE_UNAVAILABLE)
            or target.attributes.get(ATTR_TEMPERATURE) != temperature
        ):
            return False
        if not settled:
            return True
        current = target.attributes.get("current_temperature")
        return (
            isinstance(current, (int, float))
            and math.isfinite(current)
            and abs(current - temperature) <= self._comfort_tolerance + 1e-8
        )

    @callback
    def _start_sustained(self, temperature: float) -> None:
        """Start one hour of observation after a successful explicit preference."""
        self._cancel_sustained()
        if not self._sustained_conditions(temperature):
            return
        revision = self._sustained_revision

        @callback
        def record_if_sustained(now: datetime) -> None:
            if revision != self._sustained_revision:
                return
            self._sustained_cancel = None
            self._sustained_revision += 1
            if not self._sustained_conditions(temperature, settled=True):
                return
            row = self._snapshot(temperature)
            row["observation_source"] = "sustained"
            self._entry.async_create_background_task(
                self.hass, self._async_save_row(row), "collect_sustained_preference"
            )

        self._sustained_cancel = async_call_later(self.hass, SUSTAINED_PERIOD, record_if_sustained)

    def stop(self) -> None:
        """Stop the data collector."""
        self._cancel_sustained()
        if self._occupancy_unsubscribe:
            self._occupancy_unsubscribe()
            self._occupancy_unsubscribe = None
        if self._unsubscribe:
            self._unsubscribe()
            self._unsubscribe = None
