"""Sub-family rules: Civitai base-model names, the compatibility table,
and which LoRA sub-families fully match a checkpoint.

Imports nothing from the host WebUI and does no I/O: every function here
is a pure rule, exercised directly by the unit tests.

An *architecture* (``xl``, ``flux``, ...) is what detect.py reads from a
file's own tensors. A *sub-family* (``pony``, ``illustrious``, ...) splits
one architecture into groups that are structurally identical and can only
be told apart by what Civitai says the file was trained against.
"""

from __future__ import annotations

import os
import re

from . import detect

MODES: tuple[str, ...] = ("Strict", "Mixed", "Family")
DEFAULT_MODE = "Mixed"

# Read as "checkpoint: LoRA sub-families that fully match". A sub-family
# always matches itself, listed or not.
DEFAULT_COMPAT_TEXT = (
    "sdxl: sdxl\n"
    "pony: pony, sdxl\n"
    "illustrious: illustrious, noobai, sdxl, pony\n"
    "noobai: noobai, illustrious, sdxl\n"
)

# Matched against the stripped, lower-cased Civitai ``baseModel`` with
# str.startswith; first hit in table order wins, so a longer marker must
# come before any shorter one it begins with. A None target means
# "recognised, and deliberately given no sub-family": "Pony V7" is not an
# SDXL derivative, and without its own row it would fall through to the
# plain "pony" row below and be tagged as one.
_BASE_MODEL_PREFIXES: tuple[tuple[str, tuple[str, str] | None], ...] = (
    ("pony v7", None),
    ("pony", ("xl", "pony")),
    ("illustrious", ("xl", "illustrious")),
    ("noobai", ("xl", "noobai")),
    ("sdxl", ("xl", "sdxl")),
    ("sd 1", ("sd", "sd15")),
    ("flux.1", ("flux", "flux1")),
)


def from_base_model(base_model) -> tuple[str, str] | None:
    """Map a Civitai ``baseModel`` string to ``(arch, subfamily)``.

    Returns None for anything unlisted, empty, or not a string.
    """
    if not isinstance(base_model, str):
        return None
    normalised = base_model.strip().lower()
    if not normalised:
        return None
    for marker, target in _BASE_MODEL_PREFIXES:
        if normalised.startswith(marker):
            return target
    return None


def resolve(structural_arch: str, base_model) -> tuple[str, str]:
    """Combine the architecture read from the file with Civitai's answer.

    Returns ``(arch, subfamily)``, with ``""`` for "no sub-family".

    The file's own tensors always win on architecture. Civitai supplies
    the architecture only when the file's is unknown, and a Civitai answer
    that contradicts a known architecture is dropped entirely rather than
    trusted for its sub-family: a hash can be registered on Civitai under
    the wrong base model, and a wrong sub-family would dim a compatible
    model.
    """
    known = from_base_model(base_model)
    if known is None:
        return structural_arch, ""
    arch, sub = known
    if structural_arch == detect.UNKNOWN:
        return arch, sub
    if structural_arch == arch:
        return structural_arch, sub
    return structural_arch, ""


def parse_compat(text) -> dict[str, frozenset[str]]:
    """Parse the compatibility table.

    One ``checkpoint: lora, lora`` row per line, case-insensitive. Lines
    with no colon or no key are ignored, as are empty names. The key is
    always part of its own set. Never raises.
    """
    table: dict[str, frozenset[str]] = {}
    if not isinstance(text, str):
        return table
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        key = key.strip().lower()
        if not sep or not key:
            continue
        names = {name.strip().lower() for name in rest.split(",")}
        names.discard("")
        names.add(key)
        table[key] = frozenset(names) | table.get(key, frozenset())
    return table


def matching_subfamilies(checkpoint_sub: str, mode: str, compat: dict) -> list[str] | None:
    """The LoRA sub-families that fully match a checkpoint's sub-family.

    Returns None when there is no split to apply: the checkpoint has no
    sub-family, or the mode is Family. An unrecognised mode is treated as
    Mixed, the default.
    """
    if not checkpoint_sub or mode == "Family":
        return None
    if mode == "Strict":
        return [checkpoint_sub]
    listed = compat.get(checkpoint_sub) if isinstance(compat, dict) else None
    return sorted(set(listed or ()) | {checkpoint_sub})


# The architectures that are split into sub-families.
SPLIT_ARCHS: frozenset[str] = frozenset(target[0] for _, target in _BASE_MODEL_PREFIXES if target is not None)


def choices() -> list[tuple[str, str]]:
    """Every ``(arch, subfamily)`` a model can be assigned by hand: the
    sub-families in table order, then each architecture that has none, with
    ``""`` for its sub-family."""
    seen: list[tuple[str, str]] = []
    for _, target in _BASE_MODEL_PREFIXES:
        if target is not None and target not in seen:
            seen.append(target)
    return seen + [(arch, "") for arch in detect.ARCHS if arch not in SPLIT_ARCHS]


def is_choice(arch, sub) -> bool:
    return (arch, sub) in choices()


# --- guessing from names -----------------------------------------------------
#
# When Civitai does not know a file, two names can still give the
# sub-family away: the checkpoint a LoRA was trained on, which kohya-style
# trainers record as ``ss_sd_model_name``, and the file's own name. Both
# are guesses and are reported as such (source "metadata" / "filename");
# a Civitai answer or a manual choice always wins over them.
#
# Order matters: NoobAI is an Illustrious derivative and merges are often
# named for both, so the more specific name is tried first.

# Substring match on the lower-cased text. Right for checkpoint names,
# which run words together ("ponyDiffusionV6XL", "autismmixPony") and do
# not contain unrelated words.
_LOOSE_HINTS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"noob"), "noobai"),
    (re.compile(r"illustrious|ilxl"), "illustrious"),
    (re.compile(r"pony|pdxl"), "pony"),
    # Deliberately not a bare "sdxl": Pony and Illustrious checkpoints
    # carry it in their names too. Only the official base model's naming.
    (re.compile(r"sd_xl_base|sdxl_base|sd_xl_1"), "sdxl"),
)

# Whole-word match, for LoRA file names, which do contain unrelated words:
# "ponytail" is a hairstyle, and "il" is inside "detail" and "ilya". No
# "sdxl" entry at all: in a LoRA file name it only says "SDXL family".
_STRICT_HINTS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?<![a-z])noob(ai)?(?![a-z])"), "noobai"),
    (re.compile(r"(?<![a-z])(illustrious|illustriousxl|ilxl|illu|il)(?![a-z])"), "illustrious"),
    (re.compile(r"(?<![a-z])(pony|ponyxl|pdxl)(?![a-z])"), "pony"),
)


def _first_hint(text: str, table) -> str | None:
    for pattern, sub in table:
        if pattern.search(text):
            return sub
    return None


def hint_from_names(trained_on, filename, *, loose_filename: bool = False) -> tuple[str, str] | None:
    """Guess an SDXL-family sub-family from names.

    ``trained_on`` is the training checkpoint's name from the file's
    metadata (may be None); ``filename`` is the model file's own name.
    ``loose_filename`` is for checkpoints, whose file names are checkpoint
    names. Returns ``(subfamily, source)`` with source "metadata" or
    "filename", or None.
    """
    if isinstance(trained_on, str) and trained_on.strip():
        sub = _first_hint(trained_on.lower(), _LOOSE_HINTS)
        if sub is not None:
            return sub, "metadata"
    if isinstance(filename, str) and filename.strip():
        stem = os.path.splitext(os.path.basename(filename))[0].lower()
        sub = _first_hint(stem, _LOOSE_HINTS if loose_filename else _STRICT_HINTS)
        if sub is not None:
            return sub, "filename"
    return None
