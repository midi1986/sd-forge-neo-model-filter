"""Deciding when the UI preset should follow the selected checkpoint.

The host's "UI Preset" dropdown decides which sampler, step count, CFG and
resolution defaults are loaded, and remembers one checkpoint per preset.
Nothing ties it to the checkpoint actually selected: pick a Flux
checkpoint while the preset is an SDXL one and you generate with SDXL
settings.

A preset is a *name* ("SDXL", "Flux.1-Dev", or anything the user called
their own) that belongs to an architecture ("xl", "flux"); several presets
can share one. Until host release 2.3x the dropdown listed the
architectures themselves, so code that treats the two as the same thing
looks right and is wrong.

This module holds the decision only, so it can be tested without the
host. scripts/model_filter.py applies the plan and changes the dropdown.

Imports nothing from the host.
"""

from __future__ import annotations

UNKNOWN = "unknown"


def new_memory() -> dict:
    """What remember() fills in: the checkpoint each preset last had while
    the two matched, and the preset last used for each architecture."""
    return {"checkpoints": {}, "presets": {}}


def plan_switch(current_arch, preset, presets: dict, checkpoint, memory: dict) -> dict | None:
    """What to do when the selected checkpoint's architecture is not the
    active preset's.

    ``presets`` maps every available preset name to its architecture, in
    the host's order. Returns None when there is nothing to do, else::

        {"preset": <preset name>, "checkpoints": {<preset name>: <title>, ...}}

    ``checkpoints`` are changes to the host's per-preset checkpoint memory:

    - the new preset is given the checkpoint the user just picked, so that
      switching to it does not swap that checkpoint for an older one;
    - the old preset is given back the checkpoint it last had while it
      matched, because the host has just overwritten that memory with the
      mismatched checkpoint. Without this, returning to the old preset
      would load the wrong checkpoint and trigger another switch.
    """
    if not isinstance(current_arch, str) or current_arch == UNKNOWN:
        return None
    if preset not in presets or presets[preset] == current_arch:
        return None
    if not isinstance(checkpoint, str) or not checkpoint:
        return None

    candidates = [name for name, arch in presets.items() if arch == current_arch]
    if not candidates:
        return None
    last_used = memory["presets"].get(current_arch)
    target = last_used if last_used in candidates else candidates[0]

    checkpoints = {target: checkpoint}
    previous = memory["checkpoints"].get(preset)
    if previous:
        checkpoints[preset] = previous
    return {"preset": target, "checkpoints": checkpoints}


def remember(memory: dict, current_arch, preset, presets: dict, checkpoint) -> None:
    """Note the selected checkpoint as the preset's own, and the preset as
    its architecture's, while the two agree. Called on every state poll."""
    if not isinstance(current_arch, str) or presets.get(preset) != current_arch:
        return
    if isinstance(checkpoint, str) and checkpoint:
        memory["checkpoints"][preset] = checkpoint
        memory["presets"][current_arch] = preset
