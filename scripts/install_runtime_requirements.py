"""Install integration dependencies under Home Assistant's own constraints."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
manifest = json.loads(
    (root / "custom_components/learning_thermostat/manifest.json").read_text()
)
spec = importlib.util.find_spec("homeassistant")
if spec is None or spec.origin is None:
    raise SystemExit("Install Home Assistant and the test requirements first.")
constraints = Path(spec.origin).parent / "package_constraints.txt"
subprocess.check_call(
    [
        sys.executable, "-m", "pip", "install", "-c", str(constraints),
        *manifest["requirements"],
    ]
)
subprocess.check_call([sys.executable, "-m", "pip", "check"])
