"""Save a complete local evaluation report without replacing an earlier one."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def write_report(destination: Path, payload: dict[str, Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
        path = Path(staged.name)
    try:
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        try:
            destination.hardlink_to(path)
        except FileExistsError as error:
            raise ValueError("Choose an unused report path") from error
    finally:
        path.unlink()
