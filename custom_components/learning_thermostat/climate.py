"""Climate platform for the Learning Thermostat integration."""
import asyncio
from collections import deque
import logging
import math
from datetime import datetime, timedelta

from homeassistant.exceptions import HomeAssistantError, ServiceValidationError

from homeassistant.core import HomeAssistant, callback, Context
from homeassistant.util import dt as dt_util
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.components.climate import (
    ClimateEntity,
    ClimateEntityFeature,
    HVACMode,
)
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.const import (
    ATTR_TEMPERATURE,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    UnitOfTemperature,
)
from homeassistant.helpers.event import (
    async_track_time_interval,
    async_track_state_change_event,
)
from homeassistant.helpers.restore_state import RestoreEntity

from . import LearningThermostatConfigEntry
from .const import DOMAIN
from .utils import changed_setpoint, is_direct_user_action, sanitize_entity_id_for_feature, get_entry_config

_LOGGER = logging.getLogger(__name__)

# Simplified HVAC modes
HVAC_MODES = [HVACMode.OFF, HVACMode.AUTO]
# Presets define the sub-mode of AUTO
PRESET_LEARNING = "Learning"
PRESET_CONTROLLING = "Controlling"
PRESET_LEARNING_CONTROLLING = "Learning & Controlling"
PRESETS = [PRESET_LEARNING, PRESET_CONTROLLING, PRESET_LEARNING_CONTROLLING]
CONTROL_PRESETS = {PRESET_CONTROLLING, PRESET_LEARNING_CONTROLLING}
LEARNING_PRESETS = {PRESET_LEARNING, PRESET_LEARNING_CONTROLLING}

SCAN_INTERVAL = timedelta(minutes=5)
MIN_CONTROL_INTERVAL = timedelta(minutes=30)
PARALLEL_UPDATES = 1


def normalise_temperature(value: float, minimum: float, maximum: float, step: float) -> float:
    """Clamp a finite setpoint and align it with the target temperature step."""
    if not all(math.isfinite(v) for v in (value, minimum, maximum, step)):
        raise ValueError("Temperature and limits must be finite")
    if step <= 0 or maximum < minimum:
        raise ValueError("Invalid temperature limits or step")
    bounded = min(maximum, max(minimum, value))
    return round(min(maximum, max(minimum, minimum + round((bounded - minimum) / step) * step)), 8)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: LearningThermostatConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up the Learning Thermostat climate platform."""
    config = get_entry_config(entry)
    target_climate_entity = config["target_climate_entity"]
    override_duration = timedelta(minutes=config.get("override_duration", 60))
    temperature_unit = hass.config.units.temperature_unit

    async_add_entities(
        [
            LearningThermostat(
                entry,
                target_climate_entity,
                override_duration,
                temperature_unit,
            )
        ]
    )


class LearningThermostat(ClimateEntity, RestoreEntity):
    """Representation of a Learning Thermostat."""

    _attr_has_entity_name = True
    _attr_should_poll = False
    _attr_available = False
    _attr_name = None

    def __init__(
        self,
        entry: LearningThermostatConfigEntry,
        target_climate_entity: str,
        override_duration: timedelta,
        temperature_unit: UnitOfTemperature | str,
    ):
        """Initialize the thermostat."""
        self._entry = entry
        self._target_climate_entity = target_climate_entity
        self._sensor_entities = entry.runtime_data.sensor_entities
        self._data_collector = entry.runtime_data.data_collector
        self._ml_core = entry.runtime_data.ml_core
        self._override_duration = override_duration

        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="Learning Thermostat",
            model="ML Thermostat",
        )

        self._attr_temperature_unit = temperature_unit
        self._attr_supported_features = (
            ClimateEntityFeature.TARGET_TEMPERATURE
            | ClimateEntityFeature.PRESET_MODE
            | ClimateEntityFeature.TURN_ON
            | ClimateEntityFeature.TURN_OFF
        )
        self._attr_hvac_modes = HVAC_MODES

        if self._attr_temperature_unit == UnitOfTemperature.FAHRENHEIT:
            self._attr_target_temperature = 70.0
            self._attr_min_temp = 45.0
            self._attr_max_temp = 95.0
            self._attr_target_temperature_step = 1.0
        else:
            self._attr_target_temperature = 21.0
            self._attr_min_temp = 7.0
            self._attr_max_temp = 35.0
            self._attr_target_temperature_step = 0.5
        self._attr_current_temperature = None
        # A newly configured helper observes preferences without issuing commands.
        self._attr_hvac_mode = HVACMode.AUTO
        self._attr_preset_mode = PRESET_LEARNING

        self._is_override_active = False
        self._override_end_time = None
        self._prediction_task = None
        self._prediction_lock = asyncio.Lock()
        self._control_lock = asyncio.Lock()
        self._control_revision = 0
        self._last_automatic_attempt: datetime | None = None
        self._minimum_auto_delta = 0.9 if temperature_unit == UnitOfTemperature.FAHRENHEIT else 0.5
        self._prediction_contexts: deque[str] = deque(maxlen=64)
        self._recommended_temperature: float | None = None
        self._recommendation_status = "waiting_for_model"

    async def async_added_to_hass(self) -> None:
        """Run when entity about to be added."""
        await super().async_added_to_hass()

        last_state = await self.async_get_last_state()
        if last_state:
            fallback_temp = (
                70.0
                if self._attr_temperature_unit == UnitOfTemperature.FAHRENHEIT
                else 21.0
            )
            self._attr_target_temperature = last_state.attributes.get(
                ATTR_TEMPERATURE, fallback_temp
            )
            if last_state.state:
                try:
                    hvac_mode = HVACMode(last_state.state)
                    if hvac_mode in HVAC_MODES:
                        self._attr_hvac_mode = hvac_mode
                    else:
                        self._attr_hvac_mode = HVACMode.OFF
                except ValueError:
                    self._attr_hvac_mode = HVACMode.OFF
            restored_preset = last_state.attributes.get(
                "operating_preset", last_state.attributes.get("preset_mode")
            )
            if restored_preset in PRESETS:
                self._attr_preset_mode = restored_preset

            last_attempt = last_state.attributes.get("last_automatic_attempt")
            if isinstance(last_attempt, str):
                restored_attempt = dt_util.parse_datetime(last_attempt)
                if restored_attempt and restored_attempt.tzinfo and restored_attempt <= dt_util.utcnow():
                    self._last_automatic_attempt = restored_attempt

            override_ends = last_state.attributes.get("override_ends_at")
            if isinstance(override_ends, str):
                restored_end = dt_util.parse_datetime(override_ends)
                if restored_end and restored_end.tzinfo and restored_end > dt_util.now():
                    self._override_end_time = restored_end
                    self._is_override_active = True

        if self._attr_hvac_mode == HVACMode.OFF:
            self._clear_recommendation("off")
        self._sync_learning_mode()

        self.async_on_remove(
            async_track_state_change_event(
                self.hass,
                [self._target_climate_entity],
                self._async_target_climate_state_listener,
            )
        )

        target_state = self.hass.states.get(self._target_climate_entity)
        if target_state:
            self._update_target_state(target_state)

        await self._async_update_prediction_task()

    async def async_will_remove_from_hass(self) -> None:
        """Run when entity will be removed."""
        self._control_revision += 1
        self._attr_available = False
        self._data_collector.learning_enabled = False
        if self._prediction_task:
            self._prediction_task()
            self._prediction_task = None
        await super().async_will_remove_from_hass()

    @callback
    def _update_target_state(self, state):
        """Update internal state from the target climate entity."""
        available = bool(state and state.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN))
        if self._attr_available != available:
            self._control_revision += 1
        self._attr_available = available
        if self._attr_available:
            self._attr_current_temperature = state.attributes.get("current_temperature")
            target_temperature = state.attributes.get(ATTR_TEMPERATURE)
            if isinstance(target_temperature, (float, int)) and math.isfinite(target_temperature):
                self._attr_target_temperature = target_temperature
            self._attr_min_temp = state.attributes.get("min_temp", self._attr_min_temp)
            self._attr_max_temp = state.attributes.get("max_temp", self._attr_max_temp)
            self._attr_target_temperature_step = state.attributes.get(
                "target_temp_step", self._attr_target_temperature_step
            )
        else:
            self._attr_current_temperature = None
            self._clear_recommendation("off" if self._attr_hvac_mode == HVACMode.OFF else "target_unavailable")
        self.async_write_ha_state()

    @callback
    def _async_target_climate_state_listener(self, event):
        """Handle state changes for the target climate entity."""
        new_state = event.data.get("new_state")
        old_state = event.data.get("old_state")

        if old_state and new_state and old_state.state != new_state.state:
            self._control_revision += 1
            if self._attr_hvac_mode == HVACMode.AUTO:
                self._clear_recommendation("pending")

        temperature = changed_setpoint(old_state, new_state)
        if (
            temperature is not None
            and event.context.id not in self._prediction_contexts
            and event.context.parent_id not in self._prediction_contexts
        ):
            # Prefer an external command over our own prediction, regardless of
            # whether its integration can preserve the original user context.
            self._control_revision += 1
            if self._attr_hvac_mode == HVACMode.AUTO:
                self._clear_recommendation("pending")
            self._is_override_active = True
            self._override_end_time = dt_util.now() + self._override_duration

        self._update_target_state(new_state)

    @property
    def preset_mode(self):
        """Return the current preset mode."""
        return self._attr_preset_mode if self._attr_hvac_mode == HVACMode.AUTO else None

    @property
    def preset_modes(self):
        """Return a list of available preset modes."""
        return PRESETS if self._attr_hvac_mode == HVACMode.AUTO else None

    @property
    def extra_state_attributes(self):
        """Return the state attributes."""
        attrs = {
            "target_climate_entity": self._target_climate_entity,
            "model_trained": self._ml_core.is_trained,
            "is_override_active": self._is_override_active,
            "operating_preset": self._attr_preset_mode,
            "recommendation_status": self._recommendation_status,
            "recommended_temperature": self._recommended_temperature,
        }
        if self._is_override_active and self._override_end_time:
            attrs["override_ends_at"] = self._override_end_time.isoformat()
        if self._last_automatic_attempt:
            attrs["last_automatic_attempt"] = self._last_automatic_attempt.isoformat()
        return attrs

    async def async_set_temperature(self, **kwargs):
        """Set new target temperature (manual override)."""
        temperature = kwargs.get(ATTR_TEMPERATURE)
        if temperature is None:
            return

        try:
            temperature = normalise_temperature(
                float(temperature), self.min_temp, self.max_temp, self.target_temperature_step
            )
        except (TypeError, ValueError) as err:
            raise ServiceValidationError("Invalid target temperature") from err

        # Invalidate a prediction immediately, before waiting for any active write.
        self._control_revision += 1
        if self._attr_hvac_mode == HVACMode.AUTO:
            self._clear_recommendation("pending")
            self.async_write_ha_state()
        async with self._control_lock:
            context = self.context
            direct = context is not None and is_direct_user_action(context)
            observation = None
            if direct and self._data_collector.learning_enabled:
                observation = self._data_collector.capture_user_request(temperature, context)
            await self._async_set_target_climate_temp(temperature, context=context)
            if observation is not None:
                self._data_collector.save_user_request(observation)
            self._attr_target_temperature = temperature
            self._is_override_active = True
            self._override_end_time = dt_util.now() + self._override_duration
            self.async_write_ha_state()

    async def async_set_hvac_mode(self, hvac_mode):
        """Set new target hvac mode."""
        if hvac_mode not in HVAC_MODES:
            raise ServiceValidationError("Unsupported HVAC mode")
        self._control_revision += 1
        self._attr_hvac_mode = HVACMode(hvac_mode)
        self._clear_recommendation("off" if hvac_mode == HVACMode.OFF else "pending")
        self._sync_learning_mode()
        await self._async_update_prediction_task()
        self.async_write_ha_state()

    async def async_turn_on(self) -> None:
        """Turn the thermostat on."""
        await self.async_set_hvac_mode(HVACMode.AUTO)

    async def async_turn_off(self) -> None:
        """Turn the thermostat off."""
        await self.async_set_hvac_mode(HVACMode.OFF)

    async def async_set_preset_mode(self, preset_mode: str):
        """Set new preset mode."""
        if preset_mode not in PRESETS:
            raise ServiceValidationError("Unsupported preset mode")
        self._control_revision += 1
        self._attr_preset_mode = preset_mode
        self._sync_learning_mode()
        await self._async_update_prediction_task()
        self.async_write_ha_state()

    @callback
    def _sync_learning_mode(self) -> None:
        """Enable data collection only in an explicitly selected learning mode."""
        self._data_collector.learning_enabled = (
            self._attr_hvac_mode == HVACMode.AUTO
            and self._attr_preset_mode in LEARNING_PRESETS
        )
        self._data_collector.sustained_learning_enabled = (
            self._attr_hvac_mode == HVACMode.AUTO
            and self._attr_preset_mode == PRESET_LEARNING
        )

    def _control_enabled(self) -> bool:
        """Whether automatic writes are allowed by the chosen operating mode."""
        return (
            self._attr_hvac_mode == HVACMode.AUTO
            and self._attr_preset_mode in CONTROL_PRESETS
        )

    async def _async_update_prediction_task(self):
        """Start or stop the prediction task based on the current HVAC mode."""
        if self._prediction_task:
            self._prediction_task()
            self._prediction_task = None

        if self._attr_hvac_mode == HVACMode.AUTO:
            self._prediction_task = async_track_time_interval(
                self.hass, self._async_prediction_loop, SCAN_INTERVAL
            )

    async def _async_prediction_loop(self, now=None):
        """The main loop that gets predictions and sets the temperature."""
        if self._prediction_lock.locked():
            return
        async with self._prediction_lock:
            await self._async_predict_and_control()

    @callback
    def _clear_recommendation(self, status: str) -> None:
        """Clear obsolete advice and record why it is unavailable."""
        self._recommended_temperature = None
        self._recommendation_status = status

    async def _async_predict_and_control(self) -> None:
        """Obtain a prediction and recheck eligibility before sending it."""
        target = self.hass.states.get(self._target_climate_entity)
        if self._attr_hvac_mode != HVACMode.AUTO:
            self._clear_recommendation("off")
            return
        if not self.available or not target or target.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            self._clear_recommendation("target_unavailable")
            self.async_write_ha_state()
            return
        if self._is_override_active and (
            self._override_end_time is None or dt_util.now() >= self._override_end_time
        ):
            self._is_override_active = False
            self._override_end_time = None
        if not self._ml_core.is_trained:
            self._clear_recommendation("waiting_for_model")
            self.async_write_ha_state()
            return

        sensor_data = {}
        for entity_id in self._sensor_entities:
            state = self.hass.states.get(entity_id)
            feature_name = sanitize_entity_id_for_feature(entity_id)
            sensor_data[feature_name] = state.state if state else "unknown"

        revision = self._control_revision
        try:
            predicted_temp = await self._ml_core.async_predict_temperature(sensor_data)
        except Exception:
            _LOGGER.exception("Unable to refresh thermostat recommendation")
            if revision == self._control_revision and self._attr_hvac_mode == HVACMode.AUTO:
                self._clear_recommendation("prediction_failed")
                self.async_write_ha_state()
            return

        async with self._control_lock:
            if revision != self._control_revision or self._attr_hvac_mode != HVACMode.AUTO:
                return
            if not self.available or not self._ml_core.is_trained:
                self._clear_recommendation("waiting_for_model")
                self.async_write_ha_state()
                return
            if predicted_temp is None:
                self._clear_recommendation("insufficient_context")
                self.async_write_ha_state()
                return
            try:
                temperature = normalise_temperature(
                    float(predicted_temp), self.min_temp, self.max_temp,
                    self.target_temperature_step,
                )
            except (TypeError, ValueError):
                self._clear_recommendation("invalid_prediction")
                self.async_write_ha_state()
                return

            self._recommended_temperature = temperature
            self._recommendation_status = "available"
            self.async_write_ha_state()
            target = self.hass.states.get(self._target_climate_entity)
            if (
                not self._control_enabled()
                or self._is_override_active
                or self._automatic_cooldown_active()
                or not target
                or target.state in (HVACMode.OFF, STATE_UNKNOWN, STATE_UNAVAILABLE)
            ):
                return
            current = target.attributes.get(ATTR_TEMPERATURE)
            if not isinstance(current, (float, int)) or not math.isfinite(current):
                return
            minimum_delta = max(self._minimum_auto_delta, self.target_temperature_step)
            if abs(temperature - current) + 1e-8 < minimum_delta:
                return
            context = Context()
            self._prediction_contexts.append(context.id)
            self._last_automatic_attempt = dt_util.utcnow()
            try:
                await self._async_set_target_climate_temp(temperature, context=context)
            except (HomeAssistantError, TypeError, ValueError) as err:
                _LOGGER.debug("Could not apply predicted temperature: %s", err)
                self.async_write_ha_state()
                return
            # Display the target's reported setpoint rather than assuming the
            # service call was physically applied.
            self._update_target_state(self.hass.states.get(self._target_climate_entity))

    def _automatic_cooldown_active(self) -> bool:
        """Prevent repeated automatic commands within a thirty-minute period."""
        return (
            self._last_automatic_attempt is not None
            and dt_util.utcnow() - self._last_automatic_attempt < MIN_CONTROL_INTERVAL
        )

    async def _async_set_target_climate_temp(self, temperature, context=None):
        """Set the temperature on the target climate entity."""
        state = self.hass.states.get(self._target_climate_entity)
        if not state or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            raise HomeAssistantError("Target thermostat is unavailable")
        if self._target_climate_entity == self.entity_id:
            raise ServiceValidationError("A thermostat cannot control itself")
        if state.attributes.get(ATTR_TEMPERATURE) == temperature:
            return
        await self.hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": self._target_climate_entity, "temperature": temperature},
            blocking=True,
            context=context,
        )
