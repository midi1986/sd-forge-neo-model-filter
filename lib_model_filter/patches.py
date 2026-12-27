"""Guarded runtime wraps around host functions.

Every wrap falls back to the host's own behaviour on any failure: the
worst outcome is no filtering, never a broken picker.

Why this module wraps ``register_page`` instead of reading ``extra_pages``
once
--------------------------------------------------------------------------
The host (SD WebUI Forge Neo) loads builtin extensions before user
extensions (``modules/extensions.py``: ``for dirname in
[extensions_builtin_dir, extensions_dir]``), and its ``before_ui``
callbacks run in *reverse* registration order (``modules/script_callbacks
.py::before_ui_callback``: ``for c in reversed(ordered_callbacks
('before_ui')): ...``). The builtin LoRA extension
(``extensions-builtin/sd_forge_lora/scripts/lora_script.py``) registers
its ``on_before_ui`` callback at import time, but only calls
``ui_extra_networks.register_page(ExtraNetworksPageLora())`` *inside*
that callback. Because it is a builtin extension, it is imported (and so
registers its callback) before this user extension is imported. Combined
with the reversal, that means a naive ``on_before_ui`` handler in this
extension would run *before* the LoRA extension's own ``before_ui``, and
would see an empty ``extra_pages`` list every time.

The fix is to make patch installation independent of callback ordering:
wrap ``register_page`` itself so any page registered *after* installation
is tagged the moment it arrives. This is the half that does the real work
on every run observed so far -- cold start and UI reload alike -- because
the host clears the page registry immediately before ``before_ui``
callbacks fire either way (``modules/initialize.py`` calls
``ui_extra_networks.initialize()``, whose body is ``extra_pages.clear()``,
right before ``webui.py`` calls ``before_ui_callback()``). This extension
also sweeps whatever is already in ``extra_pages`` at install time, but
that sweep is defence-in-depth against a future host change (or another
extension repopulating the list before ours runs), not something a normal
run relies on -- the registry has been observed empty at this point on
every cold start and reload.
"""

from __future__ import annotations

import os
import re

_ITEM_PATCH_FLAG = "_model_filter_patched"

# Extra-networks pages whose cards are tagged, by ``page.name`` (the page
# title, lower-cased). "lora" is registered by the builtin LoRA extension
# from its own before_ui callback; "checkpoints" by the host itself, in
# ui_extra_networks.initialize(), *before* any before_ui callback -- so it
# is the one page that is normally already in extra_pages when we install.
# Tagging says what a card is; whether its pane is dimmed and reordered is
# the frontend's decision (it only does that for LoRA panes).
TAGGED_PAGES: tuple[str, ...] = ("lora", "checkpoints")
_REGISTER_PATCH_FLAG = "_model_filter_register_patched"
_REFRESH_MODELS_PATCH_FLAG = "_model_filter_refresh_models_patched"


def folder_sort_key(filename: str) -> str:
    """The text the frontend's "Sort by folder" compares: folder, then file
    name, so that a folder's models are never apart. (Comparing whole paths
    puts "a/sub/x" between "a/b" and "a/z".)

    The host compares it character by character. Therefore numbers are
    padded ("v2" before "v10"), and the two separators sort before anything
    a name can start with, the one between folder and name first: a
    folder's own models come before those in its subfolders."""
    def natural(text):
        return re.sub(r"[0-9]+", lambda m: m[0].lstrip("0").zfill(12), text.lower())

    *folders, name = re.split(r"[\\/]+", filename)
    stem, extension = os.path.splitext(name)
    return "\n".join(map(natural, folders)) + "\t" + natural(stem) + "\t" + extension.lower()


def folder_label(filename: str, roots) -> str:
    """The heading of a folder in the list: its path below the model
    folder it is in ("Chars/Old"), or that model folder's own name."""
    folder = os.path.dirname(os.path.abspath(filename))
    for root in roots:
        root = os.path.abspath(root)
        if os.path.normcase(folder) == os.path.normcase(root):
            return os.path.basename(root)
        if os.path.normcase(folder).startswith(os.path.normcase(root).rstrip(os.sep) + os.sep):
            return os.path.relpath(folder, root).replace(os.sep, "/")
    return os.path.basename(folder)


def _wrap_create_item(page, arch_for, logger, subarch_for=None, source_for=None) -> bool:
    """Wrap ``page.create_item`` so returned items carry their arch and,
    when ``subarch_for`` is given and answers non-empty, their sub-family
    (``sort_keys["subarch"]``, rendered by the host as
    ``data-sort-subarch``). The sub-family key is simply absent otherwise.

    Idempotent: calling this more than once on the same page object is a
    no-op after the first successful wrap.
    """
    if getattr(page, _ITEM_PATCH_FLAG, False):
        return True

    original = getattr(page, "create_item", None)
    if not callable(original):
        logger.warning("model-filter: lora page has no create_item; skipping")
        return False

    def tag(item):
        """Add our keys to one card's data. Never raises."""
        try:
            if not isinstance(item, dict) or not item.get("filename"):
                return item
            # list_items usually builds its items through create_item, so
            # an item can come past here twice; the second time is free.
            if "arch" in (item.get("sort_keys") or {}):
                return item
            item.setdefault("sort_keys", {})["arch"] = arch_for(item["filename"])
        except Exception:
            logger.warning(
                "model-filter: arch injection failed; leaving item untouched",
                exc_info=True,
            )
        try:
            keys = item.setdefault("sort_keys", {})
            keys["folder"] = folder_sort_key(item["filename"])
            roots = getattr(page, "allowed_directories_for_previews", list)()
            keys["dir"] = folder_label(item["filename"], [str(r) for r in roots if r])
        except Exception:
            logger.warning("model-filter: folder lookup failed", exc_info=True)
        # A separate guard from the arch tag above, on purpose: the
        # sub-family is an optional refinement, and a failure here must
        # not take the architecture tag down with it.
        if subarch_for is not None:
            try:
                subarch = subarch_for(item["filename"])
                if subarch:
                    item.setdefault("sort_keys", {})["subarch"] = subarch
                    # Nested guard: knowing where the sub-family came
                    # from is a nicety, and must not cost the tag.
                    if source_for is not None:
                        try:
                            source = source_for(item["filename"])
                            if source:
                                item["sort_keys"]["subsrc"] = source
                        except Exception:
                            logger.warning("model-filter: source lookup failed", exc_info=True)
            except Exception:
                logger.warning(
                    "model-filter: sub-family injection failed; arch tag kept",
                    exc_info=True,
                )
        return item

    def create_item(*args, **kwargs):
        # Forward transparently rather than hard-coding today's
        # (name, index=, enable_filter=) signature: a host update that adds
        # a keyword argument, or removes one whose default we'd otherwise
        # bake in here, must not turn into a TypeError that breaks every
        # extra-networks page in one pass (ui_extra_networks.py builds all
        # of them in a single loop). The host's own exception from this
        # call is deliberately left unguarded -- only the tagging is.
        return tag(original(*args, **kwargs))

    # The whole pane is built from list_items(). It used to call
    # create_item for every card; since host 2.34 the checkpoints page
    # builds its cards through a private helper instead, so wrapping
    # create_item alone silently left that pane untagged. create_item is
    # still what a single card's refresh uses, so both are wrapped.
    original_list_items = getattr(page, "list_items", None)
    if callable(original_list_items):
        def list_items(*args, **kwargs):
            for item in original_list_items(*args, **kwargs):
                yield tag(item)

        page.list_items = list_items

    page.create_item = create_item
    setattr(page, _ITEM_PATCH_FLAG, True)
    return True


def patch_lora_page(pages: list, arch_for, logger, subarch_for=None, source_for=None) -> bool:
    """Wrap create_item on every model page (see TAGGED_PAGES) found in
    ``pages``. The name is historical: it began as LoRA-only.

    ``pages`` is typically ``ui_extra_networks.extra_pages`` (or a snapshot
    of it). Returns True when at least one such page was found and is
    (now, or already) wrapped; False when none is present.
    """
    found = [p for p in pages if getattr(p, "name", None) in TAGGED_PAGES]
    if not found:
        logger.debug("model-filter: no model page to patch")
        return False
    wrapped = [_wrap_create_item(page, arch_for, logger, subarch_for, source_for) for page in found]
    return any(wrapped)


def install_lora_arch_tagging(ui_extra_networks_module, arch_for, logger, subarch_for=None, source_for=None) -> bool:
    """Order-independent installer for LoRA architecture tagging.

    Does two things, both idempotent:

    1. Tags any lora page already present in
       ``ui_extra_networks_module.extra_pages`` at install time. This is
       defence-in-depth rather than the mechanism a normal run relies on:
       the host clears ``extra_pages`` immediately before ``before_ui``
       callbacks fire, on both a cold start and a UI reload, so this list
       has been observed empty at this point every time; it only earns
       its keep if a future host change (or another extension) populates
       the list before ours runs.
    2. Wraps ``ui_extra_networks_module.register_page`` so any page
       registered *after* this call is tagged the moment it arrives --
       this is the half that does the real work, on both a cold start and
       a reload, since the builtin LoRA extension registers its page
       inside its own before_ui callback, which may run before or after
       ours depending on load order (see module docstring).

    Returns True if installation succeeded (patch is active going
    forward, or a lora page was already tagged); False if the module
    shape was unexpected. Never raises -- any failure is logged and
    swallowed so the host UI is never broken by this extension.
    """
    try:
        pages = getattr(ui_extra_networks_module, "extra_pages", None)
        if pages is None:
            logger.warning(
                "model-filter: host has no extra_pages list; skipping lora tagging"
            )
            return False

        # Runs on every call, including a repeat install that will turn out
        # to be a no-op once the _REGISTER_PATCH_FLAG check below is
        # reached -- harmless (patch_lora_page/_wrap_create_item are
        # idempotent per page via _ITEM_PATCH_FLAG) but slightly redundant
        # work on that path. Not reordered after the flag check because a
        # page can legitimately appear in extra_pages between two install
        # calls (e.g. a reload), and that page still needs tagging even
        # when register_page itself is already wrapped.
        patch_lora_page(pages, arch_for, logger, subarch_for, source_for)

        original_register_page = getattr(ui_extra_networks_module, "register_page", None)
        if not callable(original_register_page):
            logger.warning(
                "model-filter: host has no register_page function; skipping lora tagging"
            )
            return False

        if getattr(original_register_page, _REGISTER_PATCH_FLAG, False):
            # Already wrapped by an earlier call to this function.
            return True

        def register_page(*args, **kwargs):
            # Forward transparently, as with create_item above: a host
            # update that adds a parameter to register_page (or calls it
            # with `page=` as a keyword) must not raise here.
            result = original_register_page(*args, **kwargs)
            try:
                page = args[0] if args else kwargs.get("page")
                if getattr(page, "name", None) in TAGGED_PAGES:
                    _wrap_create_item(page, arch_for, logger, subarch_for, source_for)
            except Exception:
                logger.warning(
                    "model-filter: could not tag newly registered lora page",
                    exc_info=True,
                )
            return result

        setattr(register_page, _REGISTER_PATCH_FLAG, True)
        ui_extra_networks_module.register_page = register_page
        return True
    except Exception:
        logger.warning("model-filter: could not install lora tagging", exc_info=True)
        return False


class _Label(str):
    """A dropdown label that also equals the title it stands for.

    The host restores a saved dropdown default only if the saved *value*
    is among the *labels* (``check_dropdown`` in modules/ui_loadsave.py),
    which are the same thing for its own lists. With a plain-string label
    a checkpoint saved as the Refiner's or Hires-fix default would be
    dropped silently at the next start.
    """

    def __new__(cls, text, title=None):  # title optional: copying passes only the text
        label = super().__new__(cls, text)
        label.title_value = title
        return label

    def __eq__(self, other):
        return str.__eq__(self, other) is True or (self.title_value is not None and other == self.title_value)

    def __ne__(self, other):
        return not self == other

    __hash__ = str.__hash__


def order_checkpoints(titles: list, current_arch, arch_of_title, unknown: str, sub_of_title=None) -> list:
    """Return Gradio ``choices`` with compatible checkpoints listed first.

    Nothing is ever hidden: every title from ``titles`` is present in the
    result. A checkpoint whose detected architecture matches
    ``current_arch`` (or is ``unknown``) keeps its plain title as both
    label and value. A mismatched checkpoint is *not* dropped -- it gets
    an architecture-labelled entry (``(label, value)``, Gradio 4.40's
    tuple form -- see ``gradio/components/dropdown.py``) and sorts after
    every matching entry. In both cases the tuple's second element (the
    ``value`` Gradio round-trips back through ``checkpoint_change`` /
    ``on_preset_change``) is always the untouched, byte-identical title.

    Relative order within each group is preserved (stable partition).

    ``sub_of_title``, when given, resolves a title to its sub-family
    (``""`` for none). A checkpoint that has one shows it as its label --
    ``[pony]`` -- whether it matches or not, so the dropdown says which
    SDXL-family checkpoint is which; one that has none is rendered exactly
    as without ``sub_of_title``. A ``sub_of_title`` that raises is treated
    as "no sub-family" for that title. Grouping is by architecture only:
    sub-families never move a checkpoint between the two groups.

    When ``current_arch`` is falsy (no checkpoint loaded yet, or its
    architecture could not be determined), there is nothing to compare
    against, so the input list is returned unchanged and as plain
    strings -- the host's own ordering.
    """
    if not current_arch:
        return list(titles)

    def sub_of(title):
        if sub_of_title is None:
            return ""
        try:
            return sub_of_title(title) or ""
        except Exception:
            return ""

    matching, mismatched = [], []
    for title in titles:
        arch = arch_of_title(title)
        sub = sub_of(title)
        if arch == current_arch or arch == unknown:
            matching.append((_Label(f"{title}   [{sub}]", title), title) if sub else title)
        else:
            mismatched.append((_Label(f"{title}   [{sub or arch}]", title), title))
    return matching + mismatched


def patch_checkpoint_tiles(shared, order, logger) -> bool:
    """Order the list behind the Refiner's checkpoint dropdown.

    The Refiner reads ``shared.list_checkpoint_tiles`` instead of
    ``main_entry.model_choices``. That attribute is a second name for
    ``shared_items.list_checkpoint_tiles``, which model_choices calls
    directly, so replacing it here does not order that list twice.

    Same guarantees as patch_refresh_models: arguments are passed on, any
    failure returns the host's own list, and repeating it changes nothing.
    """
    original = getattr(shared, "list_checkpoint_tiles", None)
    if not callable(original):
        logger.warning("model-filter: shared.list_checkpoint_tiles is missing; skipping")
        return False
    if getattr(original, _REFRESH_MODELS_PATCH_FLAG, False):
        return True

    def ordered(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            return order(result)
        except Exception:
            logger.warning("model-filter: checkpoint ordering failed; returning host result unchanged", exc_info=True)
        return result

    setattr(ordered, _REFRESH_MODELS_PATCH_FLAG, True)
    shared.list_checkpoint_tiles = ordered
    return True


def patch_refresh_models(main_entry, order, logger) -> bool:
    """Order the checkpoint choices the host's dropdowns are filled from.

    Host 2.34 moved that list into ``main_entry.model_choices``:
    ``refresh_models`` returns it, and the Hires-fix dropdown reads it
    directly. Where it exists it is the one function wrapped (wrapping
    both would order the list twice); on an older host ``refresh_models``
    is, and everything below applies to either.

    ``main_entry.refresh_models`` (``modules_forge/main_entry.py``) is a
    plain module-level function, looked up fresh from the module's
    globals every time it is called -- both by the closure inside
    ``make_checkpoint_manager_ui`` and by the handful of other call sites
    that reach it via ``main_entry.refresh_models()`` or a function-local
    ``from modules_forge.main_entry import refresh_models``. None of
    those call sites cache a reference at *module import* time, so
    replacing the ``refresh_models`` attribute on the ``main_entry``
    module object (as this function does) is visible to all of them the
    next time any of them runs. Unlike for the LoRA extra-networks page,
    there is no callback-ordering hazard here: no other
    ``on_before_ui`` callback creates or replaces ``refresh_models``
    itself, so it does not matter whether our callback runs before or
    after any other extension's.

    ``order`` receives the checkpoint title list returned by the
    original function and must return a same-shaped list of plain
    strings or ``(label, value)`` tuples; any failure -- including the
    host itself no longer returning a ``(checkpoints, modules)`` pair --
    is logged once and the host's own, completely untouched result is
    returned instead, so the dropdown is never left broken.

    The wrapper also forwards its own call arguments transparently
    (``*args, **kwargs``) rather than hard-coding today's zero-parameter
    signature, so a future host call site that passes an argument
    ``refresh_models`` doesn't have today does not raise either.

    Idempotent: calling this more than once on the same ``main_entry``
    module is a no-op after the first successful wrap.
    """
    target = "model_choices" if callable(getattr(main_entry, "model_choices", None)) else "refresh_models"
    original = getattr(main_entry, target, None)
    if not callable(original):
        logger.warning("model-filter: main_entry has no model list function; skipping")
        return False
    if getattr(original, _REFRESH_MODELS_PATCH_FLAG, False):
        return True

    def ordered(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            checkpoints, modules = result
            return order(checkpoints), modules
        except Exception:
            # Covers both an ordering failure AND a host result that no
            # longer unpacks into exactly two values -- either way, the
            # only safe fallback is the host's own result, untouched.
            logger.warning(
                "model-filter: checkpoint ordering failed; returning host result unchanged",
                exc_info=True,
            )
        return result

    setattr(ordered, _REFRESH_MODELS_PATCH_FLAG, True)
    setattr(main_entry, target, ordered)
    return True
