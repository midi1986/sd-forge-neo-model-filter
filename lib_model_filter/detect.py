"""Architecture detection from safetensors headers.

Imports nothing from the host WebUI: this module must run standalone
under tools/ and in tests.
"""

from __future__ import annotations

import json
import re
import struct
from typing import Any

UNKNOWN = "unknown"

ARCHS: tuple[str, ...] = (
    "sd", "xl", "flux", "klein", "qwen", "lumina",
    "zit", "wan", "anima", "ernie", "pid", "krea",
    "qwen21", "moss",
)

MAX_HEADER_BYTES = 64 * 1024 * 1024


def read_header(path: str, *, max_bytes: int = MAX_HEADER_BYTES) -> dict[str, Any] | None:
    """Return the safetensors header dict, or None if unreadable.

    Reads only the leading length prefix and the JSON header; no tensor
    data is touched. Never raises.
    """
    try:
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) < 8:
                return None
            size = struct.unpack("<Q", prefix)[0]
            if size <= 0 or size > max_bytes:
                return None
            blob = f.read(size)
            if len(blob) < size:
                return None
            header = json.loads(blob)
    except (OSError, ValueError, RecursionError):
        # RecursionError is separate from ValueError: json.loads raises it
        # (not a JSONDecodeError) for pathologically deep nesting, and
        # read_header's contract -- relied on directly by tools/scan_report.py
        # -- is that it never raises, for any header content.
        return None
    return header if isinstance(header, dict) else None


# Checked against the (stripped, lower-cased) declared value using plain
# str.startswith, first match in table order wins. Entries must be ordered
# most-specific-first whenever one marker's text could appear as a prefix
# of another's: "stable-diffusion-xl" is tested before the shorter
# "stable-diffusion-v1"/"sd_1"/"sd_v1" forms for that reason.
#
# "krea" and "flux" need no such ordering relative to each other, and this
# table previously got that wrong: it treated "krea" as a Flux finetune
# label that could appear *after* a leading "flux" token ("FLUX.1-Krea-dev"),
# and gave it special boundary-anchored containment matching to reach it.
# That premise was false. FLUX.1 Krea is an ordinary Flux model -- the
# host's own README lists it among the plain Flux models, and its own
# detector (huggingface_guess/detection.py) has no special case for it at
# all -- so a real FLUX.1 Krea identifier always begins with "flux" and
# belongs to the "flux" entry below. "krea" alone names a different,
# unrelated architecture: Krea 2, a distinct TextFusionTransformer design
# (see the "txtfusion." marker in _KEY_MARKERS below) whose real identifiers
# begin with "krea" outright. Neither is ever a prefix of the other, so
# plain startswith matching resolves both correctly with no ordering
# dependency and no containment matching needed.
_METADATA_PREFIXES: tuple[tuple[str, str], ...] = (
    ("stable-diffusion-xl", "xl"),
    ("sdxl", "xl"),
    ("stable-diffusion-v1", "sd"),
    ("sd_1", "sd"),
    ("sd_v1", "sd"),
    ("krea", "krea"),
    ("flux", "flux"),
    ("anima", "anima"),
    ("qwen", "qwen"),
    ("wan", "wan"),
    ("lumina", "lumina"),
    ("ernie", "ernie"),
    ("moss", "moss"),
)


_METADATA_FIELDS: tuple[str, ...] = ("ss_base_model_version", "modelspec.architecture")


def arch_from_metadata(metadata: dict) -> str | None:
    """Tier 1: architecture as declared by the training tool.

    Returns None when nothing is declared or the value is unrecognised.
    """
    if not isinstance(metadata, dict):
        return None
    for field in _METADATA_FIELDS:
        value = metadata.get(field)
        if not isinstance(value, str):
            continue
        normalised = value.strip().lower()
        for marker, arch in _METADATA_PREFIXES:
            if normalised.startswith(marker):
                return arch
    return None


# Cross-attention context width identifies the UNet family when a LoRA
# carries no text-encoder tensors at all.
_CONTEXT_DIM_ARCH: dict[int, str] = {768: "sd", 2048: "xl"}

# Ordered most-specific-first. Each entry is (substring, arch).
_KEY_MARKERS: tuple[tuple[str, str], ...] = (
    ("double_blocks", "flux"),
    ("single_transformer_blocks", "flux"),
    # Kohya-style key naming for Flux single-stream blocks, e.g.
    # "lora_unet_single_blocks_0_linear1...". Distinct string from
    # "single_transformer_blocks" (neither is a substring of the other),
    # so order relative to it is safe.
    ("single_blocks", "flux"),
    # Krea 2 is a distinct TextFusionTransformer design (backend/nn/krea.py
    # in the host) -- it is NOT a Flux variant and carries no
    # double_blocks/single_blocks at all, unlike FLUX.1 Krea (an ordinary
    # Flux finetune, matched by the flux markers above). The host's own
    # detector recognises Krea 2 by this exact tensor
    # (modules_forge/packages/huggingface_guess/detection.py:254), so tier 2
    # can answer "krea" directly for it with no family-refinement fallback
    # needed.
    ("txtfusion.", "krea"),
    # A LoRA need not touch that text part at all, so its other names count
    # too. Taken from the host (backend/nn/krea.py, and krea2_to_diffusers in
    # modules_forge/packages/comfy/utils.py for the diffusers spelling), "_"
    # being how LyCORIS and kohya join the same names. No other model there
    # uses them. The separator after "to_gate" is on purpose: LTX has
    # "to_gate_logits".
    ("txtfusion_", "krea"),
    ("text_fusion", "krea"),
    ("attn.wq", "krea"),
    ("attn_wq", "krea"),
    ("attn.wk", "krea"),
    ("attn_wk", "krea"),
    ("attn.wv", "krea"),
    ("attn_wv", "krea"),
    ("attn.to_gate.", "krea"),
    ("attn_to_gate.", "krea"),
    ("cap_embedder", "lumina"),
    # Qwen-Image 2.1 and MOSS-Image: tensor names the host's own detector
    # keys on (huggingface_guess/detection.py, the "Qwen Image 2.1" and
    # "MOSS-Image" branches). The "." forms are the checkpoint names; the
    # "_" forms are what a kohya-style LoRA key for the same module would
    # look like, which is inferred, not observed -- there was no such file
    # in the library to check against. The 2.1 markers must stay above the
    # original Qwen's "img_mod"/"txt_mod" ones below: the two share a
    # transformer_blocks container and nothing says a 2.1 file cannot also
    # match those.
    ("txt_in.text_norm", "qwen21"),
    ("img_mlp.gate_up", "qwen21"),
    ("img_mlp_gate_up", "qwen21"),
    ("shared_block_modulation", "moss"),
    ("ffn_up_gate", "moss"),
    # Qwen-Image's modulation is a Sequential indexed ".1" (diffusers:
    # "img_mod.1"/"txt_mod.1"; kohya-underscored: "img_mod_1"/"txt_mod_1"),
    # distinct from Flux's DoubleStreamBlock modulation Linear
    # ("img_mod.lin"/"img_mod_lin"). A bare "img_mod"/"txt_mod" substring
    # also matches Flux and was only safe while double_blocks/single_blocks
    # were checked first; anchoring to ".1"/"_1" removes that dependency
    # so a Klein/FLUX.2-family file without the literal "double_blocks"/
    # "single_blocks" strings can't be mislabelled qwen.
    ("img_mod.1", "qwen"),
    ("img_mod_1", "qwen"),
    ("txt_mod.1", "qwen"),
    ("txt_mod_1", "qwen"),
    # Deliberately specific rather than keying off Anima's generic
    # "blocks.N.*_attn" container: Wan shares that same generic container
    # (block-indexed self_attn/cross_attn) with no fixture in this corpus
    # to catch a collision, so a broad "diffusion_model.blocks."/
    # "lora_unet_blocks_" marker would silently shadow Wan as anima. These
    # two adaln/output-proj tensor names are Anima-only structure that Wan
    # does not carry (Wan's projections are "cross_attn.k"/"cross_attn.o"
    # style, no "adaln_modulation_cross_attn" and no "*_output_proj").
    ("adaln_modulation_cross_attn", "anima"),
    ("cross_attn_output_proj", "anima"),
    ("conditioner.embedders.1", "xl"),
    # Broader fallback: the "conditioner.embedders." prefix itself (sgm's
    # dual-conditioner design) is SDXL-specific even when a truncated or
    # partial header only retains embedders.0 and never reaches embedders.1.
    ("conditioner.embedders.", "xl"),
    # Ordering-dependent, not self-sufficient: kohya also names Flux's
    # CLIP-L text encoder "lora_te1_" (flux_006.json carries 216 such
    # keys), so these two only resolve correctly for a Flux LoRA that
    # trains its CLIP encoder because double_blocks/single_blocks are
    # checked earlier in this tuple. Do not move these above the flux
    # markers.
    ("lora_te2_", "xl"),
    ("lora_te1_", "xl"),
    ("lora_te_text_model", "sd"),
    ("cond_stage_model.", "sd"),
)

# SD1's UNet spatial-transformer depth is always 1, so it never emits a
# "transformer_blocks_1" (or higher) tensor inside its attention stages;
# SDXL's deeper stages use depth 2/4/10. This lets a UNet-only LoRA (e.g.
# LoKr, with no text-encoder tensors and non-standard lora_down/up shapes)
# be told apart from SD1 even when _context_dim_arch's shape heuristic
# can't read a factorized weight.
#
# The bare substring "transformer_blocks_1" is NOT anchored to a UNet: it
# is also a substring of "single_transformer_blocks_10" (and _11, _12...),
# so a plain kohya-underscored diffusion-transformer LoRA whose block
# index reaches double digits (verified against flux_009.json, whose 250
# keys include 198 occurrences of "single_transformer_blocks_10_..._to_k")
# would falsely match. Anchoring to the sgm/ldm UNet container names
# (input_blocks/output_blocks/middle_block) removes that false positive;
# middle_block uses one numeric index before "transformer_blocks", the
# input/output stages use two, and both "." and "_" separators are kohya-
# and diffusers-observed forms respectively.
#
# The second alternative is the same rule in diffusers' naming
# (down_blocks_1_attentions_0_transformer_blocks_1). Slider LoRAs trained
# without cross-attention ("noxattn") use it and offer nothing else to go
# by: no text encoder, no context width, no metadata. Checked against 1601
# files: it fits all 8 that were undetected, and no file known not to be xl.
_UNET_DEEP_TRANSFORMER_RE = re.compile(
    r"(?:(?:input_blocks|output_blocks|middle_block)[._]\d+(?:[._]\d+)?"
    r"|(?:(?:down|up)_blocks[._]\d+|mid_block)[._]attentions[._]\d+)"
    r"[._]transformer_blocks[._][1-9]"
)


def _context_dim_arch(header: dict) -> str | None:
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if "attn2_to_k" not in key and "attn2.to_k" not in key:
            continue
        shape = value.get("shape") if isinstance(value, dict) else None
        if isinstance(shape, list) and len(shape) == 2:
            # Guard against a malformed/non-numeric shape entry (e.g. a
            # string or None) so a single bad header can never raise out
            # of this module's "never raises" tier-2 contract.
            try:
                dim = int(shape[1])
            except (TypeError, ValueError):
                continue
            arch = _CONTEXT_DIM_ARCH.get(dim)
            if arch is not None:
                return arch
    return None


def arch_from_keys(header: dict) -> str | None:
    """Tier 2: architecture from tensor names and shapes.

    Never inspects __metadata__, so it stays an independent signal from
    arch_from_metadata. Returns None when nothing matches.
    """
    if not isinstance(header, dict):
        return None
    names = [k for k in header if k != "__metadata__"]
    if not names:
        return None

    joined = "\n".join(names)
    for marker, arch in _KEY_MARKERS:
        if marker in joined:
            return arch

    if _UNET_DEEP_TRANSFORMER_RE.search(joined):
        return "xl"

    return _context_dim_arch(header)


# Architectures whose tensor naming is identical to a parent family, because
# they are finetunes or variants of it with no definitional marker of their
# own. Tier 2 can only ever answer the parent for these, so a tier 1 answer
# naming the variant against a tier 2 answer of the parent is a refinement
# of the same architecture, not a contradiction.
#
# "krea" is deliberately NOT here. Krea 2 has its own definitional-shaped
# key marker ("txtfusion.", above) that tier 2 answers directly, so it needs
# no refinement fallback; and FLUX.1 Krea is a plain Flux finetune whose
# declared metadata already starts with "flux" (see _METADATA_PREFIXES), so
# it is never even seen as "krea" by tier 1 in the first place. A prior
# version of this dict conflated the two under one "krea" entry.
_ARCH_FAMILY: dict[str, str] = {
    "klein": "flux",
}

# Markers that DEFINE an architecture rather than hint at it -- only these may
# override a declared value. Every entry must be structurally impossible in
# any other architecture. Deliberately excluded: lora_te1_ and lora_te2_,
# because kohya names Flux's CLIP-L encoder lora_te1_ and its T5 encoder
# lora_te2_, so a second text encoder does not prove SDXL. Keep this list
# minimal; it can only ever be as trustworthy as its weakest entry.
_DEFINITIONAL_MARKERS: tuple[tuple[str, str], ...] = (
    ("double_blocks", "flux"),
    ("single_transformer_blocks", "flux"),
    ("single_blocks", "flux"),
    ("conditioner.embedders.1", "xl"),
)


def _definitional_arch(header: dict) -> str | None:
    """The architecture the tensors *prove*, or None if nothing is decisive."""
    joined = "\n".join(k for k in header if k != "__metadata__")

    # The single-marker table must run before the compound rule below. A
    # header carrying "double_blocks" (a flux marker) alongside "lora_te2_"
    # and "input_blocks" would otherwise satisfy the compound rule first and
    # be proven "xl", contradicting a correct flux declaration -- the two
    # layers of this module would then disagree with each other on that
    # input (arch_from_keys checks double_blocks first and answers "flux").
    # See tests/test_definitional_override.py for the regression case.
    for marker, arch in _DEFINITIONAL_MARKERS:
        if marker in joined:
            return arch

    # Compound rule: neither half is decisive alone. "input_blocks" is the sgm
    # UNet container, shared by SD1 and SDXL; "lora_te2_" is a second text
    # encoder, which kohya also emits for Flux's T5. Together they can only be
    # SDXL -- Flux has no sgm UNet, and SD1 has no second text encoder. Only
    # reached when no single marker above already proved something, so a
    # flux marker (double_blocks/single_blocks/single_transformer_blocks)
    # co-occurring with these two always wins the flux answer instead.
    if "input_blocks" in joined and "lora_te2_" in joined:
        return "xl"

    return None


def detect_arch(path: str) -> str:
    """Full detection ladder. Returns an ARCHS entry or UNKNOWN. Never raises.

    Declared metadata wins, with one exception: when it contradicts a marker
    that *defines* an architecture, the tensors win. Measured against the real
    library, 25 of 1609 LoRAs declare "sd_1.5" while carrying hundreds of Flux
    tensors and zero SD tensors -- a known trainer defect.

    The exception is deliberately narrow. A declaration that merely refines
    what the tensors show is kept: Klein is a Flux variant with identical
    tensor naming, so tier 2 answers "flux" for it and can never answer
    "klein". Treating that as a contradiction would destroy klein detection
    outright, which is why _ARCH_FAMILY exists. Krea 2 needs no such
    exemption: its "txtfusion." tensor is definitional-shaped enough for
    tier 2 to answer "krea" directly, and FLUX.1 Krea is an ordinary Flux
    finetune whose metadata already starts with "flux".
    """
    try:
        header = read_header(path)
        if header is None:
            return UNKNOWN
        return _arch_from_header(header)
    except Exception:
        return UNKNOWN


def _arch_from_header(header: dict) -> str:
    declared = arch_from_metadata(header.get("__metadata__") or {})
    if declared is not None:
        proven = _definitional_arch(header)
        contradicted = proven is not None and _ARCH_FAMILY.get(declared, declared) != proven
        arch = proven if contradicted else declared
    else:
        arch = arch_from_keys(header)
    return arch if arch in ARCHS else UNKNOWN


# Tensor-name prefixes only a full checkpoint has (a LoRA patches these
# modules but never contains them under these names).
_CHECKPOINT_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.", "first_stage_model.", "conditioner.", "cond_stage_model.",
)


def detect_model(path: str) -> tuple[str, tuple[str, str] | None]:
    """detect_arch plus, for SDXL-family files, a guess at the sub-family
    from names: ``(arch, (subfamily, source) | None)``. One header read
    for both. Never raises.

    The guess is offered only for "xl", the one architecture whose
    sub-families are structurally identical; see subfamily.hint_from_names
    for what it looks at and how far it is trusted.
    """
    try:
        header = read_header(path)
        if header is None:
            return UNKNOWN, None
        arch = _arch_from_header(header)
        if arch != "xl":
            return arch, None

        from . import subfamily  # subfamily imports this module

        metadata = header.get("__metadata__")
        trained_on = metadata.get("ss_sd_model_name") if isinstance(metadata, dict) else None
        is_checkpoint = any(key.startswith(_CHECKPOINT_PREFIXES) for key in header)
        hint = subfamily.hint_from_names(trained_on, path, loose_filename=is_checkpoint)
        return arch, hint
    except Exception:
        return UNKNOWN, None
