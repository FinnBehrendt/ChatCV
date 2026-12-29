"""Export the application contract without mixing startup logs into JSON."""

import json
from pathlib import Path

from main import app

Path("frontend/openapi.json").write_text(json.dumps(app.openapi()), encoding="utf-8")
