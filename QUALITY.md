# Integration quality roadmap

Target: Platinum-equivalent quality for a custom Home Assistant integration.
This is a project objective, not an official Home Assistant certification.

Reference: https://contributors.home-assistant.io/core/quality-scale/rules/

## Baseline and evidence

- Home Assistant 2026.12+, Python 3.14.2+, official matching pytest environment.
- CI checks minimum supported, latest stable and prerelease environments,
  Ruff, hassfest and HACS. Coverage is measured but not yet enforced.
- Native config entry runtime data, lifecycle-owned background tasks and
  event-driven climate updates.
- Registered climate entities become unavailable when unloaded; availability
  follows the target climate entity.
- New entries default to learning without automatic control; Off disables both.
- Training CSV schema changes preserve historical columns and model retraining
  publishes only a successfully persisted compatible model.

## Remaining work (not claimed as complete)

| Area | Acceptance criteria |
| --- | --- |
| Bronze | Validate target capabilities and duplicates at configuration and setup; complete config-flow tests; dependency transparency; installation/removal instructions and branding. |
| Silver | Correct unload/reload and availability paths; actionable exceptions; no repeated unavailable logs; at least 95% meaningful integration test coverage. |
| Gold | Native reconfiguration; translated errors, presets and icons; privacy-preserving diagnostics; documented limits, examples, recovery and repairs. |
| Platinum | Strict typing enforced by CI; nonblocking async interfaces, with CPU and disk work isolated in an executor. Web-session injection is not applicable to this local-only helper. |
| Learning | Deterministic training and prediction, explicit feature schema, robust missing data, atomic storage, validation against a simple baseline, no training/control races. |
| Control | Safe bounded setpoints, no writes to unavailable targets, correct manual override precedence, no feedback loops, opt-in control, restart and failure tests. |
| Deployment | Validate on an actual Home Assistant installation without automatically enabling control of a real heating system. |

Do not claim a rule is complete merely because a file or stub exists. Reassess
against the official rules and tests after each phase. No external network,
reauthentication or discovery is expected for a local helper.

## Licence

MIT; see [LICENSE](LICENSE).
