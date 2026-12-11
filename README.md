# Learning Thermostat for Home Assistant

Learning Thermostat is a custom Home Assistant integration that wraps an
existing thermostat and learns from the temperature setpoints you choose. Start
in Learning mode to collect examples without changing the thermostat
automatically. Shadow mode can show what the model would have suggested before
you enable control.

It's a development integration, not a replacement for the thermostat's own
controls or safety limits. See [configuration and troubleshooting](DOCUMENTATION.md)
and [quality and validation notes](QUALITY.md) for more detail.

## Requirements

- Home Assistant 2026.12.0 or newer (Python 3.14.2+).
- A supported climate entity and optional Home Assistant sensors.

The machine-learning dependencies now use NumPy 2.x. Previously saved models may
not be compatible with the updated libraries; keep the training CSV and retrain
if an old model cannot be loaded.

## Configuration

Select an available climate entity supporting a single temperature setpoint. Each
underlying thermostat can have only one learning helper. To change the underlying
thermostat, create a new helper rather than reusing unrelated training data.

Diagnostics expose aggregate health only, not sensor names, values or learned preferences.

## Operating modes

The learning climate entity wraps an existing thermostat. It does not change the
underlying thermostat's HVAC mode or directly switch heating equipment on or off.

- **Auto / Learning** (default for new entries): observe manual setpoint changes,
  but never automatically send temperature commands.
- **Auto / Controlling**: apply model predictions without adding new training data.
- **Auto / Learning & Controlling**: learn from manual changes and apply predictions.
- **Off**: suspend both learning and automatic control. Explicit manual setpoint
  commands through the helper still work, subject to target availability.

Existing saved control modes are restored. A manual temperature override suspends
automatic predictions for the configured duration, including after restart if the
override is still active. External setpoint changes, including other automations and physical thermostat
adjustments, pause automatic control. Only changes with a direct HA user context
are used as training labels; integrations that do not preserve user context cannot
reliably distinguish physical adjustments from automation commands.
Control also pauses while the underlying thermostat is off. Automatic commands
are limited to one attempt every 30 minutes and must change the reported setpoint
by at least 0.5 °C (0.9 °F), or one thermostat step if larger. The helper displays
the actual reported setpoint after automatic commands rather than assuming success.
Manual commands are not rate-limited. Explicit user setpoints sent through the
helper are recorded even when confirming the existing temperature, provided the
service call succeeds and learning is enabled. This offers a way to provide
positive preference examples without repeatedly changing the temperature.
Control requires a trained model, a valid target and an
explicit controlling preset.

## Shadow mode

In Learning mode, the helper evaluates a validated model every five minutes and
exposes its suggested setpoint in the climate entity's `recommended_temperature`
attribute. `recommendation_status` explains when advice is unavailable. The
reported target temperature remains separate. Recommendations are also available
while automatic commands are paused by overrides, cooldown or an off target.
No automatic write is made in Learning mode.

## How the model earns permission to control

A minimum of 30 valid manual observations across at least seven distinct days
is required. The most recent quarter of observed days (at least two days) is
held out to compare a constant median, a time-based schedule and a sensor-aware
random forest. The simplest model is preferred unless a more complex one
improves mean absolute error by at least 0.1 °C (0.18 °F). Automatic control
requires an error of no more than 1 °C (1.8 °F) on those held-out observations.
This is evidence about manual setpoint prediction, not proof of comfort or
energy savings. Models are trained on up to 2,000 observations from the last
180 days and expire after 90 days without a recent training observation.
Training observations are weighted by recency with a 45-day half-life; validation
errors remain unweighted and are calculated only on the held-out days. This
favours changing preferences without assuming that old preferences are invalid.
If any selected context model sensor feature is missing, unusable or has a
previously unseen categorical state, the integration falls
back to an independently validated time-based or constant model. If that simpler
model did not meet the error threshold, automatic prediction abstains entirely.
Context models screen sensor features for predictive association using training
data only, exclude rare categories and cap the model at eight sensor features.
The selected contextual model must still beat simpler models on held-out days.
Screening tests rank correlation and binned nonlinear associations, penalises
sparse categories, and deliberately excludes missing readings from relevance
scores. It is not causal and may miss interaction-only features. Diagnostics
report both the screened feature count and the number used by the selected model.

### Observation provenance

Explicit preferences are recorded as direct observations. Historical rows without
a source marker remain direct observations. The model supports lower-weight
sustained observations, but their collection is not enabled by default. Weak
observations cannot satisfy sample-count or day-count requirements, influence
sensor screening, appear in validation, or keep an otherwise stale model alive.
They carry one quarter of the weight of a direct observation, and never crowd
direct observations out of the training budget.

### Optional sustained preferences

Choose an occupancy binary sensor in advanced settings to opt in. It must mean
that the relevant room is occupied when on. In Learning-only mode, after an
explicit preference has been saved, the helper can record one additional weak
observation if the same active setpoint is held for an hour, occupancy remains
confirmed throughout, and the thermostat reports a current temperature within
0.5 °C (0.9 °F) of the setpoint at the end. Any setpoint or HVAC mode change,
loss of occupancy, or switch out of Learning cancels the observation. This is
not direct evidence of comfort; it is a low-weight continuation of an explicit
preference. There is no passive inference from model-generated setpoints or
unoccupied periods. Clearing the occupancy selector disables collection and
excludes previously inferred observations from subsequent models.

## Development

Use Python 3.14.2 or newer in a virtual environment:

```sh
python -m pip install -r requirements_test.txt
python scripts/install_runtime_requirements.py
ruff check .
python -m pytest --cov=custom_components.learning_thermostat --cov-report=term-missing
```

CI checks the minimum supported Home Assistant version and the latest stable
release, with a non-blocking prerelease check. It also runs HACS and hassfest
validation.

## Installation

### HACS (custom repository)

This repository is not advertised as a HACS catalogue listing. For development
testing, add `https://github.com/Moohan/HA-Learning-thermostat` as a custom
repository of type **Integration** and select a development version if HACS
offers one. Otherwise use the manual method below.

### Manual installation (test instance)

1. Copy `custom_components/learning_thermostat` into the `custom_components` directory in your Home Assistant configuration.
2. Restart the test instance, then go to **Settings → Devices & services → Add integration** and select **Learning Thermostat**.
3. Choose an existing single-setpoint climate entity. Leave the helper in **Learning** while you collect observations.

## AI Disclaimer

This project was vibe coded with the assistance of Google Jules / Google Gemini.

## Licence

[MIT](LICENSE).
