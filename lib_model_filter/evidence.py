"""Why a model was recognised as what it is, in plain words, for the card
popup.

Read-only, run for one model at a time when its popup opens. It explains
detect.py's answer and never decides anything itself: only facts that
support that answer are listed, and whatever disagrees with it (Civitai,
the preset saved in Forge, the file's own training info, a manual choice)
becomes a note. Imports nothing from the host.
"""

from __future__ import annotations

import re

from . import detect, subfamily, usermeta

# Names for people. An architecture not listed is shown by its own key.
ARCH_NAMES: dict[str, str] = {
    "sd": "SD 1.5",
    "xl": "SDXL",
    "flux": "Flux",
    "klein": "Flux Klein",
    "krea": "Krea 2",
    "qwen": "Qwen-Image",
    "qwen21": "Qwen-Image 2.1",
    "anima": "Anima",
    "lumina": "Lumina",
    "wan": "Wan",
    "zit": "Z-Image",
    "ernie": "ERNIE-Image",
    "pid": "PiD",
    "moss": "MOSS-Image",
}

# SD 1.5's UNet has attention layers from its first image block on; SDXL's
# starts at the second. Both naming styles: diffusers' down_blocks_0 and
# sgm's input_blocks 1 and 2. Checked against 1601 files: true for every
# sd file, and for xl only in three that hold both sets of layers.
_FIRST_BLOCK_ATTENTION_RE = re.compile(
    r"down_blocks[._]0[._]attentions|(?<![a-z\d])input_blocks[._][12][._]1[._]|_input_blocks_[12]_1_"
)


def arch_name(arch) -> str:
    return ARCH_NAMES.get(arch, str(arch))


def _same_arch(a, b) -> bool:
    """Klein is a Flux variant: naming one where the other is meant is not
    a contradiction."""
    family = detect._ARCH_FAMILY
    return family.get(a, a) == family.get(b, b)


def _text_widths(header: dict) -> set[int]:
    """Widths of the text input (cross-attention) that are known to belong
    to one architecture."""
    widths = set()
    for key, value in header.items():
        if "attn2_to_k" not in key and "attn2.to_k" not in key:
            continue
        shape = value.get("shape") if isinstance(value, dict) else None
        if isinstance(shape, list) and len(shape) == 2 and shape[1] in detect._CONTEXT_DIM_ARCH:
            widths.add(shape[1])
    return widths


def _structure_facts(arch: str, header: dict, names: str) -> list[str]:
    facts = []
    widths = _text_widths(header)
    if arch == "sd":
        if 768 in widths:
            facts.append("Its text input is 768 wide, as in SD 1.5 (SDXL: 2048).")
        if "lora_te_text_model" in names or "cond_stage_model." in names:
            facts.append("One text encoder, named as in SD 1.5 (SDXL has two).")
        if _FIRST_BLOCK_ATTENTION_RE.search(names):
            facts.append("It has attention layers in the first image block, where SDXL has none.")
    elif arch == "xl":
        if 2048 in widths:
            facts.append("Its text input is 2048 wide, as in SDXL (SD 1.5: 768).")
        if "lora_te2_" in names or "conditioner.embedders.1" in names:
            facts.append("Two text encoders, as in SDXL (SD 1.5 has one).")
        if detect._UNET_DEEP_TRANSFORMER_RE.search(names):
            facts.append("Its attention stages are more than one block deep, which SD 1.5's never are.")
    if not facts:
        for marker, marked in detect._KEY_MARKERS:
            if marker in names and _same_arch(marked, arch):
                facts.append(f'It has "{marker}" layers, which identify {arch_name(marked)}.')
                break
    return facts


def explain_header(header) -> dict:
    """``{"facts", "notes", "trained_on"}`` for one file's header."""
    result = {"facts": [], "notes": [], "trained_on": None}
    if not isinstance(header, dict) or not header:
        return result
    metadata = header.get("__metadata__")
    metadata = metadata if isinstance(metadata, dict) else {}
    arch = detect._arch_from_header({**header, "__metadata__": metadata})

    trained_on = metadata.get("ss_sd_model_name")
    if isinstance(trained_on, str) and trained_on.strip():
        result["trained_on"] = re.split(r"[\\/]", trained_on.strip())[-1] or None
    if arch == detect.UNKNOWN:
        return result

    names = "\n".join(k for k in header if k != "__metadata__")
    result["facts"] = _structure_facts(arch, header, names)

    declared = detect.arch_from_metadata(metadata)
    if declared is not None:
        raw = next(metadata[f] for f in detect._METADATA_FIELDS
                   if isinstance(metadata.get(f), str) and detect.arch_from_metadata({f: metadata[f]}))
        if _same_arch(declared, arch):
            result["facts"].append(f'Its training info says "{raw}".')
        else:
            result["notes"].append(
                f'Its training info says "{raw}", but the layers are {arch_name(arch)}. '
                "Some training tools write the wrong name.")
    if arch == "xl" and 768 in _text_widths(header) and _FIRST_BLOCK_ATTENTION_RE.search(names):
        result["notes"].append("The file also contains a set of SD 1.5 layers.")
    return result


def contradictions(known: dict, preset) -> list[str]:
    """Notes on everything that disagrees with the file. ``known`` is what
    FilterState.describe returns, ``preset`` the one saved in Forge."""
    actual = known.get("structural_arch")
    if not actual or actual == detect.UNKNOWN:
        return []
    built_for = arch_name(actual)
    notes = []

    base_model = known.get("base_model")
    listed = subfamily.from_base_model(base_model)
    if listed is not None and not _same_arch(listed[0], actual):
        notes.append(
            f'Civitai lists it as "{base_model}", but the file is built for {built_for}. '
            "The file decides, so Civitai's answer is not used.")
    if preset and not _same_arch(preset, actual):
        notes.append(
            f"The preset saved for it in Forge is {arch_name(preset)}, but the file is built for {built_for}.")
    override = known.get("override")
    if override and not _same_arch(override[0], actual):
        notes.append(
            f"You set it to {arch_name(override[0])} by hand, but the file is built for {built_for}. "
            "That changes how it is sorted, not what it works with.")
    return notes


def why_no_subfamily(known: dict) -> str | None:
    """Why the badge says ``xl ?``; None when it does not."""
    arch = known.get("arch")
    if known.get("subarch") or arch not in subfamily.SPLIT_ARCHS:
        return None
    base_model = known.get("base_model")
    if base_model:
        listed = subfamily.from_base_model(base_model)
        if listed is not None and not _same_arch(listed[0], arch):
            return "Sub-family not known: Civitai's answer does not fit the file."
        return f'Sub-family not known: Civitai only says "{base_model}".'
    if arch != "xl":
        return "Sub-family not known: there is no Civitai answer for it."
    if known.get("hint"):
        return "Sub-family not known: there is no Civitai answer, and guessing from names is switched off."
    return "Sub-family not known: there is no Civitai answer, and its names give no hint."


def explain(path: str, known: dict) -> dict:
    """Everything above for one model file. Never raises: a popup without
    an explanation is still a useful popup."""
    result = {"facts": [], "notes": [], "trained_on": None, "no_subfamily": None}
    try:
        result.update(explain_header(detect.read_header(path)))
    except Exception:
        pass
    try:
        result["notes"] = contradictions(known, usermeta.read_preset(path)) + result["notes"]
        result["no_subfamily"] = why_no_subfamily(known)
    except Exception:
        pass
    return result
