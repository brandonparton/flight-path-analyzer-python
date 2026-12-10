"""Publish complete local text artifacts, including during concurrent runs."""

import os
import tempfile
from pathlib import Path


def write_text(path: Path, contents: str, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staging = Path(handle.name)
    try:
        staging.write_text(contents, encoding="utf-8", newline="")
        if exclusive:
            os.link(staging, path)
        else:
            os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
