"""The file that keeps manual sub-family choices between sessions.

``{absolute path: [arch, subfamily]}`` as JSON. Kept apart from both
caches on purpose: a cache can be deleted and rebuilt, these cannot, and
neither Rescan nor "Re-check Civitai" may touch them.

Imports nothing from the host.
"""

from __future__ import annotations

import json
import os
import tempfile


def load(path: str) -> dict[str, tuple[str, str]]:
    """The saved choices; ``{}`` when the file is missing or unreadable.
    Entries that are not a pair of strings are dropped."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        key: (value[0], value[1])
        for key, value in data.items()
        if isinstance(value, list) and len(value) == 2 and all(isinstance(part, str) for part in value)
    }


def save(path: str, mapping: dict) -> None:
    """Write the choices atomically. Raises OSError on failure, so the
    caller can decide what a failed save means."""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({key: list(value) for key, value in mapping.items()}, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
