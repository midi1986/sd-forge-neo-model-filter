"""Write the detected architecture into each model's own "Preset" field.

The host keeps per-model user metadata in a ``<name>.json`` file next to
the model, edited through the card's metadata editor. Two fields in it name
the model's preset, with the host's preset names as values:

    LoRA         "sd version"   (sd_forge_lora/ui_edit_user_metadata.py)
    checkpoint   "sd_arch"      (modules/ui_extra_networks_checkpoints_user_metadata.py)

The host uses the LoRA one for its own "Filter Lora based on selected
Preset" option. Filling these in by hand for a large library is the chore
this module removes.

Imports nothing from the host: the list of valid preset names and the
architecture lookup are passed in.

These files belong to the user. The rules, all enforced by plan_update and
write_presets:

- A preset the user has set to a valid name is never changed, even when
  detection disagrees.
- Every other field in the file is preserved.
- A file that cannot be read as a JSON object is not touched at all.
- A file that needs no change is not rewritten.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile

logger = logging.getLogger("model-filter")

LORA_KEY = "sd version"
CHECKPOINT_KEY = "sd_arch"

# The host's own "not set" value.
UNSET = "Unknown"

UPDATED = "updated"
ALREADY_SET = "already_set"
CONFLICT = "conflict"
UNDETECTED = "undetected"
ERRORS = "errors"


def plan_update(metadata: dict, key: str, arch, valid) -> tuple[str, dict | None]:
    """Decide what to do with one model's metadata.

    Returns ``(outcome, new_metadata)``; ``new_metadata`` is a new dict to
    write when the outcome is "updated", else None.

    The current value counts as *set* only when it is one of ``valid``
    (the host's preset names). Anything else -- missing, "Unknown", or a
    name from an older host version such as "SDXL" -- is read by the host
    as unset, and is treated the same way here.
    """
    if not isinstance(arch, str) or arch not in valid:
        return UNDETECTED, None
    current = metadata.get(key)
    if isinstance(current, str) and current != UNSET and current in valid:
        return (ALREADY_SET if current == arch else CONFLICT), None
    updated = dict(metadata)
    updated[key] = arch
    return UPDATED, updated


def _sidecar_path(model_path: str) -> str:
    return os.path.splitext(model_path)[0] + ".json"


def _read_sidecar(path: str) -> dict | None:
    """The sidecar's content, ``{}`` when there is no file, or None when a
    file exists but is not a readable JSON object."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def read_preset(model_path: str) -> str | None:
    """The preset saved for a model in Forge, or None. Reads only."""
    data = _read_sidecar(_sidecar_path(model_path)) or {}
    for key in (LORA_KEY, CHECKPOINT_KEY):
        value = data.get(key)
        if isinstance(value, str) and value and value != UNSET:
            return value
    return None


def _write_sidecar(path: str, metadata: dict) -> None:
    # Same formatting the host's own editor writes (indent=4,
    # ensure_ascii=False), via a temp file so a crash mid-write cannot
    # leave a half-written file where the user's notes used to be.
    folder = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(metadata, f, indent=4, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_presets(files, arch_for, valid) -> dict[str, int]:
    """Fill in the preset field for every ``(model_path, key)`` in ``files``.

    ``arch_for(model_path)`` gives the detected architecture; ``valid`` is
    the host's list of preset names. Returns a count per outcome. Never
    raises: a file that fails is counted and skipped.
    """
    valid = set(valid)
    summary = {UPDATED: 0, ALREADY_SET: 0, CONFLICT: 0, UNDETECTED: 0, ERRORS: 0}
    for model_path, key in files:
        try:
            arch = arch_for(model_path)
            # Decide before reading: an undetected model needs no file
            # access at all, and must not get an empty sidecar created.
            if not isinstance(arch, str) or arch not in valid:
                summary[UNDETECTED] += 1
                continue
            sidecar = _sidecar_path(model_path)
            metadata = _read_sidecar(sidecar)
            if metadata is None:
                summary[ERRORS] += 1
                continue
            outcome, updated = plan_update(metadata, key, arch, valid)
            if updated is not None:
                _write_sidecar(sidecar, updated)
            summary[outcome] += 1
        except Exception:
            logger.warning("model-filter: could not write preset for %s", model_path, exc_info=True)
            summary[ERRORS] += 1
    return summary


def describe(summary: dict) -> str:
    """One line for the log and the progress line."""
    parts = [f"{summary.get(UPDATED, 0)} set", f"{summary.get(ALREADY_SET, 0)} already set"]
    if summary.get(CONFLICT):
        parts.append(f"{summary[CONFLICT]} kept (differs from detection)")
    if summary.get(UNDETECTED):
        parts.append(f"{summary[UNDETECTED]} not detected")
    if summary.get(ERRORS):
        parts.append(f"{summary[ERRORS]} failed")
    return "Presets written: " + ", ".join(parts)
