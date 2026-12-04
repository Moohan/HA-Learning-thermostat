"""Check training labels and persistence independently of the predictor."""

from unittest.mock import Mock

import pytest

from homeassistant.core import Context, Event, State

from custom_components.learning_thermostat.data_collector import DataCollector
from custom_components.learning_thermostat.storage import read_training_snapshot


@pytest.mark.parametrize(
    ("context", "enabled", "old", "new", "expected"),
    [
        (Context(user_id="user"), True, 20, 21, True),
        (Context(user_id="user", parent_id="parent"), True, 20, 21, False),
        (Context(), True, 20, 21, False),
        (Context(user_id="user"), False, 20, 21, False),
        (Context(user_id="user"), True, 20, 20, False),
        (Context(user_id="user"), True, None, 21, False),
    ],
)
async def test_learning_event(hass, tmp_path, context, enabled, old, new, expected):
    entry = Mock()
    # Schedule real tasks as tracked foreground work for deterministic testing.
    entry.async_create_background_task.side_effect = lambda hass, coro, name: hass.async_create_task(coro, name)
    path = str(tmp_path / "training.csv")
    collector = DataCollector(hass, "climate.target", ["sensor.outside"], path, entry=entry)
    await collector.async_setup()
    collector.learning_enabled = enabled
    hass.states.async_set("sensor.outside", "7")
    collector._async_handle_initial_learning_state_change(Event(
        "state_changed",
        {"old_state": State("climate.target", "heat", {"temperature": old}),
         "new_state": State("climate.target", "heat", {"temperature": new})},
        context=context,
    ))
    hass.states.async_set("sensor.outside", "9")
    await hass.async_block_till_done()
    content = await hass.async_add_executor_job(read_training_snapshot, path)
    assert len(content.splitlines()) == (2 if expected else 1)
    if expected:
        assert ",7,21.0" in content
    collector.stop()


async def test_explicit_preference_is_recorded_once(hass, tmp_path):
    entry = Mock()
    entry.async_create_background_task.side_effect = lambda hass, coro, name: hass.async_create_task(coro, name)
    path = str(tmp_path / "training.csv")
    collector = DataCollector(hass, "climate.target", ["sensor.outside"], path, entry=entry)
    await collector.async_setup()
    collector.learning_enabled = True
    hass.states.async_set("sensor.outside", "7")
    context = Context(user_id="user")
    row = collector.capture_user_request(21, context)
    collector._async_handle_initial_learning_state_change(Event(
        "state_changed",
        {"old_state": State("climate.target", "heat", {"temperature": 20}),
         "new_state": State("climate.target", "heat", {"temperature": 21})},
        context=context,
    ))
    collector.save_user_request(row)
    await hass.async_block_till_done()
    content = await hass.async_add_executor_job(read_training_snapshot, path)
    assert len(content.splitlines()) == 2
    collector.stop()


async def test_storage_failure_does_not_prevent_setup_and_recovers(hass, tmp_path):
    from unittest.mock import patch

    entry = Mock()
    entry.async_create_background_task.side_effect = lambda hass, coro, name: hass.async_create_task(coro, name)
    retrain = Mock()
    collector = DataCollector(hass, "climate.target", [], str(tmp_path / "training.csv"), retrain, entry=entry)
    with patch.object(collector._store, "initialise", side_effect=OSError("disk full")):
        await collector.async_setup()
    assert not collector.storage_available
    collector.learning_enabled = True
    await collector.async_collect_data_point(21)
    assert collector.storage_available
    retrain.assert_called_once()
    collector.stop()
