"""Tests for setpoint safeguards."""

import math

import pytest

from custom_components.learning_thermostat.climate import normalise_temperature


@pytest.mark.parametrize(
    ("value", "minimum", "maximum", "step", "expected"),
    [
        (21.24, 7, 35, 0.5, 21),
        (21.26, 7, 35, 0.5, 21.5),
        (-10, 7, 35, 0.5, 7),
        (50, 7, 35, 0.5, 35),
        (70.8, 45, 95, 1, 71),
        (20.4, 7.2, 30.2, 0.5, 20.2),
    ],
)
def test_normalise_temperature(value, minimum, maximum, step, expected):
    """Predictions respect the target thermostat's range and resolution."""
    assert normalise_temperature(value, minimum, maximum, step) == expected


@pytest.mark.parametrize(
    ("value", "minimum", "maximum", "step"),
    [(math.nan, 7, 35, 0.5), (math.inf, 7, 35, 0.5), (20, 7, 35, 0), (20, 35, 7, 0.5)],
)
def test_invalid_temperature(value, minimum, maximum, step):
    """Reject non-finite predictions and invalid thermostat limits."""
    with pytest.raises(ValueError):
        normalise_temperature(value, minimum, maximum, step)
