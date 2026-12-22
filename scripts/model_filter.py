"""sd-forge-model-filter: host entry point.

Registers settings and callbacks. All host coupling lives here and in
lib_model_filter/patches.py; the rest of the package is host-free.
"""

import html
import logging
import os
import sys

import gradio as gr
from fastapi import APIRouter, Depends, HTTPException, Request

from modules import script_callbacks, shared

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

from lib_model_filter import autopreset, civitai, detect, overrides, patches, scan, state, subfamily, trash, usermeta  # noqa: E402

logger = logging.getLogger("model-filter")

CACHE_PATH = os.path.join(EXT_ROOT, "cache", "arch_cache.json")
# Hashes and Civitai answers. Deliberately a separate file from the
# architecture cache: rescan() deletes that one, and must never cost the
# hashes, which take a full read of every model file to rebuild.
CIVITAI_CACHE_PATH = os.path.join(EXT_ROOT, "cache", "civitai_cache.json")
# Sub-families set by hand. Not a cache: nothing rebuilds it, and neither
# rescan() nor recheck_civitai() may touch it.
OVERRIDES_PATH = os.path.join(EXT_ROOT, "cache", "overrides.json")


def model_roots() -> list[str]:
    from modules import paths

    return [
        os.path.join(paths.models_path, "Lora"),
        os.path.join(paths.models_path, "Stable-diffusion"),
    ]


_HELP_GENERAL = """
<p><b>Model Filter</b> detects what every checkpoint and LoRA was built for and
uses it in the pickers.</p>
<ul>
<li><b>LoRA tab:</b> LoRAs that do not fit the selected checkpoint are dimmed
and moved to the end. The switches for that, and for hiding them, are above
the LoRA list, as is how strictly sub-families must match.</li>
<li><b>Checkpoint dropdown:</b> checkpoints of another architecture are listed
last, with a label such as <code>[flux]</code>.</li>
<li><b>LoRA and Checkpoints tabs:</b> each card has a badge with the result,
and the chips above the cards filter by it.</li>
</ul>
"""

_HELP_SUBFAMILIES = """
<p><b>Sub-families.</b> The <i>architecture</i> (<code>xl</code>,
<code>flux</code>, <code>sd</code>, ...) is read from the model file itself.
Pony, Illustrious, NoobAI and plain SDXL all share the architecture
<code>xl</code> and cannot be told apart that way, so the <i>sub-family</i>
(<code>pony</code>, <code>illustrious</code>, <code>noobai</code>,
<code>sdxl</code>, <code>sd15</code>, <code>flux1</code>) is looked up on
Civitai.</p>
<p><code>sdxl</code> means the model is plain SDXL. <code>xl ?</code> means
it is SDXL-shaped but its sub-family is not known; such models are never
lightly dimmed. A badge starting with <code>~</code> is a guess. Click any
badge to see where its result came from, the model's Civitai page and
trigger words, and to set the sub-family by hand.</p>
<p>LoRA cards have three levels: <b>full match</b>
(normal), <b>same architecture, sub-family not a match</b> (lightly dimmed),
and <b>different architecture</b> (strongly dimmed, last).</p>
"""


_HELP_PRESETS = """
<p><b>Presets in the models' metadata.</b> Forge keeps a preset for every
model: <i>Preset</i> in a LoRA's metadata editor, <i>Model Arch</i> in a
checkpoint's (the pencil icon on a card). Forge's own option
<i>Filter Lora based on selected Preset</i> hides LoRAs by that field, but
only for models where it has been filled in. <b>Write presets</b> fills it in
for the whole library from what this extension detected, using Forge's
preset names (<code>sd</code>, <code>xl</code>, <code>flux</code>, ...).
Values from older Forge versions such as <code>SDXL</code> or
<code>Flux</code>, which Forge now reads as "Unknown", are replaced too.</p>
"""


def _html_option(text: str, section):
    """A read-only block of explanation in the settings page, the way the
    host does it for its own sections (modules/shared_options.py)."""
    from modules import options

    info = options.OptionHTML(text)
    info.section = section
    return info


def _add_help(key: str, text: str, section) -> None:
    # Purely explanatory: a host without OptionHTML (or with a changed
    # one) must still get every real setting below.
    try:
        shared.opts.add_option(key, _html_option(text, section))
    except Exception:
        logger.warning("model-filter: could not add settings help text", exc_info=True)


def _add_action(key: str, button: str, on_click, text: str, section) -> None:
    """A button with its explanation next to it.

    The host's settings page has no buttons of its own, only settings, and
    its ``refresh=`` icon always needs a field to sit next to. So this is a
    read-only text entry (OptionHTML: never saved) whose component also
    creates the button. The host builds it inside the page, with ``label``,
    ``value`` and ``elem_id``, and keeps the returned component.
    """
    def component(**kwargs):
        with gr.Row(elem_classes="model-filter-action"):
            clickable = gr.Button(button, elem_id=f"{kwargs.get('elem_id', key)}_button", scale=0)
            described = gr.HTML(elem_classes="model-filter-action-text", **kwargs)
        clickable.click(fn=on_click, inputs=[], outputs=[])
        return described

    try:
        info = _html_option(html.escape(text), section)
        info.component = component
        shared.opts.add_option(key, info)
    except Exception:
        logger.warning("model-filter: could not add the '%s' button", button, exc_info=True)


def _on_rescan_click():
    rescan()
    gr.Info("Model Filter: scanning the model library. The cards update by themselves when it is done.")


def _on_write_presets_click():
    # Waits for the result, unlike a scan: it takes a few seconds at most.
    text = _write_presets_now()
    if text:
        gr.Info(f"Model Filter: {text}")
    else:
        gr.Warning("Model Filter: the presets could not be written; see the console.")


def _on_recheck_click():
    if recheck_civitai():
        gr.Info("Model Filter: asking Civitai again. Progress is shown in the Model Filter box at the top.")
    else:
        gr.Warning("Model Filter: the Civitai lookup is off. Turn it on and click Apply settings first.")


def on_ui_settings():
    section = ("model_filter", "Model Filter")

    _add_help("model_filter_help_general", _HELP_GENERAL, section)
    shared.opts.add_option(
        "model_filter_enabled",
        shared.OptionInfo(True, "Enable the model filter", section=section)
        .info("off restores the stock pickers, including badges and filter chips"),
    )
    shared.opts.add_option(
        "model_filter_dim_opacity",
        shared.OptionInfo(0.35, "Opacity of LoRAs that do not fit", gr.Slider,
                          {"minimum": 0.1, "maximum": 1.0, "step": 0.05}, section=section)
        .info("a different architecture than the checkpoint, while Dim is on above the LoRA list"),
    )

    shared.opts.add_option(
        "model_filter_auto_preset_switch",
        shared.OptionInfo(False, "Switch the UI preset to match the selected checkpoint", section=section)
        .info("picking a Flux checkpoint while an SDXL preset is active switches to your Flux preset, and with "
              "it the sampler, steps, CFG and size defaults. Each preset keeps its own checkpoint; with several "
              "presets for one architecture, the one you used last is chosen"),
    )
    shared.opts.add_option(
        "model_filter_allow_delete",
        shared.OptionInfo(False, "Allow deleting models", section=section)
        .info("adds a Delete button to the popup that opens when you click a card's badge, and one below the LoRA list "
              "for all LoRAs shown, once you have selected a type such as 'flux' above it. Both ask first, then move "
              "the models, their previews and their .json / .txt / .civitai.info files to the Recycle Bin (on Linux: the "
              "trash) and remove folders that are empty. When other computers can reach the WebUI (--listen, --share), "
              "this needs a login: start it with --gradio-auth name:password"),
    )
    _add_action("model_filter_action_rescan", "Rescan models", _on_rescan_click,
                "Reads the header of every model file again. Takes well under a minute and keeps the Civitai results.",
                section)

    _add_help("model_filter_help_presets", _HELP_PRESETS, section)
    _add_action("model_filter_action_presets", "Write presets", _on_write_presets_click,
                "Fills the Preset / Model Arch field of every LoRA and checkpoint that has none. "
                "A preset you set yourself is never changed.",
                section)
    shared.opts.add_option(
        "model_filter_auto_presets",
        shared.OptionInfo(False, "Write detected presets automatically after every scan", section=section)
        .info("the same as the button, on its own at startup and after every rescan, "
              "so newly added models get their preset without any action"),
    )

    _add_help("model_filter_help_subfamilies", _HELP_SUBFAMILIES, section)
    shared.opts.add_option(
        "model_filter_guess",
        shared.OptionInfo(True, "Guess sub-families from training metadata and file names", section=section)
        .info("used only where there is no Civitai answer; nothing is sent anywhere. "
              "A guessed badge is marked with ~, and you can correct any model by clicking its badge"),
    )
    shared.opts.add_option(
        "model_filter_civitai_enabled",
        shared.OptionInfo(False, "Look up sub-families on Civitai (sends file hashes to civitai.com)",
                          section=section)
        .info("off = nothing is sent; answers fetched earlier stay in use. The first run reads every model file once to hash it, in the "
              "background; progress is shown above the cards in the LoRA and Checkpoints tabs"),
    )
    _add_action("model_filter_action_recheck", "Ask Civitai again", _on_recheck_click,
                "Looks up every model again without hashing the files again. Useful when a model has since been "
                "published or re-categorised there. Needs the lookup above to be on.",
                section)
    # Set by the switches above the LoRA list (_OPTIONS). Saved like any
    # setting; without a section the host does not show them on this page.
    hidden = (None, "Model Filter")
    for key, default in (("model_filter_mode", subfamily.DEFAULT_MODE), ("model_filter_unfit_dim", True),
                         ("model_filter_unfit_last", True), ("model_filter_unfit_hide", False)):
        shared.opts.add_option(key, shared.OptionInfo(default, key, section=hidden))
    shared.opts.add_option(
        "model_filter_compat",
        shared.OptionInfo(subfamily.DEFAULT_COMPAT_TEXT,
                          "Compatibility table (checkpoint: LoRA sub-families that fully match)",
                          gr.Textbox, {"lines": 6}, section=section)
        .info("used when Mixed is selected above the LoRA list. One line per checkpoint sub-family, e.g. 'pony: pony, sdxl' = "
              "under a Pony checkpoint, Pony and SDXL LoRAs are full matches. "
              "Names: sdxl, pony, illustrious, noobai, sd15, flux1"),
    )
    shared.opts.add_option(
        "model_filter_related_opacity",
        shared.OptionInfo(0.7, "Opacity of LoRAs of another sub-family", gr.Slider,
                          {"minimum": 0.1, "maximum": 1.0, "step": 0.05}, section=section)
        .info("the lightly dimmed level, e.g. an Illustrious LoRA under a Pony checkpoint"),
    )
    try:
        # call=False: registering must not itself start a lookup. Turning
        # the setting on later starts one without needing a restart;
        # turning it off is picked up by the running job's should_stop.
        shared.opts.onchange("model_filter_civitai_enabled", _start_civitai_lookup, call=False)
    except Exception:
        logger.warning("model-filter: could not watch the Civitai setting", exc_info=True)


def rescan():
    """Drop the cache and scan every model again, in the background."""
    # Only the architecture cache. CIVITAI_CACHE_PATH is left alone on
    # purpose: see the comment where it is defined.
    try:
        os.remove(CACHE_PATH)
    except OSError:
        pass
    # Flip scan_complete back to False so the frontend can observe a fresh
    # false -> true transition once this rescan finishes, and react to it
    # (see javascript/model_filter.js) instead of staying stuck at True
    # from whatever scan completed before this one.
    state.STATE.mark_scan_started()
    _start_scan()


# Whether the WebUI asks for a name and password (--gradio-auth).
_LOGIN = False


def _json_only(request: Request):
    """A web page open in the same browser can send requests here as well,
    login included, but not with this content type: the browser asks the
    server first, and the host does not allow it."""
    if request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
        raise HTTPException(415)


def _add_routes(app):
    """The host's login only protects Gradio's own routes. This applies
    the same check, Gradio's /login_check, to the ones of this extension;
    it lets everyone pass when there is no login."""
    global _LOGIN
    _LOGIN = False
    check = next((r.endpoint for r in app.routes if getattr(r, "path", None) == "/login_check"), None)
    router = APIRouter(dependencies=[Depends(_json_only)] + ([Depends(check)] if check else []))
    state.register_routes(router)
    app.include_router(router)
    _LOGIN = bool(check and (getattr(app, "auth", None) or getattr(app, "auth_dependency", None)))


def on_app_started(demo, app):
    try:
        _add_routes(app)
    except Exception:
        logger.warning("model-filter: could not register state route", exc_info=True)

    _start_scan()


def _start_scan():
    cache = scan.ArchCache(CACHE_PATH)
    scan.start_background_scan(model_roots(), cache, on_done=lambda result: _scan_done(result, cache))


def _scan_done(result: dict, cache=None):
    state.STATE.set_archs(result)
    if cache is not None:
        try:
            state.STATE.seed_hints(cache.snapshot_hints())
        except Exception:
            logger.warning("model-filter: could not read name-based guesses", exc_info=True)
    logger.info("model-filter: classified %d models", len(result))
    if getattr(shared.opts, "model_filter_auto_presets", False):
        _write_presets_now()
    _start_civitai_lookup()


# --- presets in the models' own metadata ------------------------------------


def _preset_files() -> list[tuple[str, str]]:
    """Every model file with the metadata key its preset lives under."""
    lora_root = os.path.normcase(os.path.abspath(model_roots()[0])) + os.sep
    files = []
    for path in scan.iter_model_files(model_roots()):
        is_lora = os.path.normcase(os.path.abspath(path)).startswith(lora_root)
        files.append((path, usermeta.LORA_KEY if is_lora else usermeta.CHECKPOINT_KEY))
    return files


def _write_presets_now() -> str | None:
    """Fill in the preset field of every model that has none. Returns the
    result as one line of text, or None if it failed."""
    try:
        from modules_forge.presets import PresetArch

        summary = usermeta.write_presets(_preset_files(), state.STATE.arch_for, PresetArch.choices())
        text = usermeta.describe(summary)
        logger.info("model-filter: %s", text)
        # The host built its cards (and applies its own preset filter)
        # from the old metadata, so rebuild them when anything changed.
        state.STATE.set_notice(text, refresh_cards=summary.get(usermeta.UPDATED, 0) > 0)
        return text
    except Exception:
        logger.warning("model-filter: could not write presets", exc_info=True)
    return None


# --- Civitai sub-families ---------------------------------------------------


def _civitai_enabled() -> bool:
    return bool(getattr(shared.opts, "model_filter_civitai_enabled", False))


# The switches above the LoRA list, and the settings they are kept in.
_OPTIONS = {
    "dim": "model_filter_unfit_dim",
    "last": "model_filter_unfit_last",
    "hide": "model_filter_unfit_hide",
    "mode": "model_filter_mode",
}


def _read_options() -> dict:
    return {name: getattr(shared.opts, key) for name, key in _OPTIONS.items()}


def _write_option(name, value) -> bool:
    key = _OPTIONS[name]
    if getattr(shared.opts, key) != value:
        if not shared.opts.set(key, value):
            return False
        shared.opts.save(shared.config_filename)
    return True


def _filter_config():
    """(enabled, mode, compat) for state.STATE, read fresh on every use so
    a settings change needs no restart and no rescan."""
    return (
        _civitai_enabled(),
        getattr(shared.opts, "model_filter_mode", subfamily.DEFAULT_MODE),
        _compat_table(),
        bool(getattr(shared.opts, "model_filter_guess", True)),
    )


_COMPAT_MEMO = {"text": None, "table": {}}


def _compat_table():
    """The parsed compatibility table. _filter_config runs once per card
    while a pane is built, so the text is parsed only when it changes."""
    text = getattr(shared.opts, "model_filter_compat", subfamily.DEFAULT_COMPAT_TEXT)
    if text != _COMPAT_MEMO["text"]:
        _COMPAT_MEMO["text"] = text
        _COMPAT_MEMO["table"] = subfamily.parse_compat(text)
    return _COMPAT_MEMO["table"]


def _civitai_details(path):
    """What Civitai said about one model beyond its base model (name,
    version, trigger words), for the card popup."""
    entry = civitai.shared_cache(CIVITAI_CACHE_PATH).entry(path)
    details = entry.get("details") if entry else None
    return details if isinstance(details, dict) and details else None


def _save_overrides(mapping):
    overrides.save(OVERRIDES_PATH, mapping)


def _delete_allowed() -> bool:
    """Read on every request."""
    return (
        bool(getattr(shared.opts, "model_filter_allow_delete", False))
        and bool(getattr(shared.opts, "model_filter_enabled", True))
    )


def _delete_denied() -> str | None:
    """Anyone who can open the WebUI can also change its settings, so the
    setting protects nothing once other computers can reach it (--listen,
    --share, ...). Then there has to be a login."""
    if _LOGIN or not getattr(shared.cmd_opts, "disable_extension_access", True):
        return None
    return "other computers can reach this WebUI and it has no login. Start it with --gradio-auth name:password"


def _in_use(path) -> str | None:
    """Why this model must not be deleted right now, or None."""
    from modules import sd_models

    def same(other):
        return bool(other) and os.path.normcase(os.path.abspath(other)) == os.path.normcase(os.path.abspath(path))

    if same(_current_path()):
        return "it is the selected checkpoint; select another one first"
    loaded = sd_models.model_data.forge_loading_parameters.get("checkpoint_info")
    if same(getattr(loaded, "filename", None)):
        return "it is the loaded checkpoint; generate with another one first"
    return None


def _after_delete(path):
    """Have the host re-read its own list, so the deleted model can no
    longer be picked by name."""
    from modules import ui_extra_networks

    lora_root = os.path.normcase(os.path.abspath(model_roots()[0])) + os.sep
    name = "lora" if os.path.normcase(os.path.abspath(path)).startswith(lora_root) else "checkpoints"
    for page in ui_extra_networks.extra_pages:
        if page.name == name:
            page.refresh()


def _current_path():
    """File path of the currently selected checkpoint, or None."""
    from modules import sd_models

    title = getattr(shared.opts, "sd_model_checkpoint", None)
    if not title:
        return None
    info = sd_models.get_closet_checkpoint_match(title)
    return getattr(info, "filename", None) or None


def _sub_of_title(title):
    from modules import sd_models

    info = sd_models.get_closet_checkpoint_match(title)
    filename = getattr(info, "filename", None)
    return state.STATE.subarch_for(filename) if filename else ""


def _known_hash(path):
    """A SHA-256 the host has already computed for this file, if any.

    Only checkpoints: `CheckpointInfo.sha256` is the host's own cached
    full-file SHA-256 (validated against the file's mtime when the info
    object is built), which is exactly what the lookup needs, and
    checkpoints are the files where skipping a hash saves the most. The
    host's LoRA hashes live in a different cache and are a different,
    header-less hash, so they are not reused.
    """
    from modules import sd_models

    wanted = os.path.normcase(os.path.abspath(path))
    for info in list(sd_models.checkpoints_list.values()):
        filename = getattr(info, "filename", None)
        if filename and os.path.normcase(os.path.abspath(filename)) == wanted:
            return getattr(info, "sha256", None)
    return None


def _lookup_order(paths: list[str]) -> tuple[list[str], int]:
    """Selected checkpoint first, then LoRAs, then everything else.
    Returns the ordered list and how many of its leading entries make up
    the first two groups.

    The selected checkpoint decides what every LoRA is compared against,
    so it is worth knowing first; LoRAs are small and numerous, so they
    resolve quickly and are what the pane actually shows; the remaining
    checkpoints are the slow, large files and only feed dropdown labels.
    """
    try:
        current = _current_path()
    except Exception:
        current = None
    current = os.path.normcase(os.path.abspath(current)) if current else None
    lora_root = os.path.normcase(os.path.abspath(model_roots()[0])) + os.sep

    def rank(path):
        key = os.path.normcase(os.path.abspath(path))
        if key == current:
            return 0
        return 1 if key.startswith(lora_root) else 2

    ordered = sorted(paths, key=rank)
    return ordered, sum(1 for path in ordered if rank(path) < 2)


def _start_civitai_lookup():
    """Start the background lookup if the setting is on and no job is
    already running. Safe to call from any thread, any number of times."""
    try:
        if not _civitai_enabled() or civitai.RUNNER.running:
            return
        paths, quick_phase = _lookup_order(scan.iter_model_files(model_roots()))
        cache = civitai.shared_cache(CIVITAI_CACHE_PATH)

        def on_progress(done, total):
            state.STATE.set_civitai_progress(done, total)
            # The selected checkpoint and every LoRA are now resolved, and
            # that is everything the LoRA pane needs. Publish it here
            # rather than at the very end: what remains is hashing the
            # other checkpoints, which can take far longer than all of
            # the above and only feeds dropdown labels.
            if done == quick_phase and quick_phase < total:
                state.STATE.set_base_models(cache.snapshot_base_models(), completed=False)

        state.STATE.mark_civitai_started(len(paths))
        started = civitai.RUNNER.start(
            paths,
            cache,
            known_hash=_known_hash,
            should_stop=lambda: not _civitai_enabled(),
            on_progress=on_progress,
            on_done=_civitai_done,
        )
        if started:
            logger.info("model-filter: Civitai lookup started for %d models", len(paths))
    except Exception:
        logger.warning("model-filter: could not start the Civitai lookup", exc_info=True)


def _civitai_done(result: dict, completed: bool):
    state.STATE.set_base_models(result, completed)
    if not completed:
        state.STATE.mark_civitai_stopped()
    elif getattr(shared.opts, "model_filter_auto_presets", False):
        # Civitai can name the architecture of a file whose own header
        # gave nothing, so a few more presets may be known now.
        _write_presets_now()
    logger.info(
        "model-filter: Civitai lookup %s; %d models have a known base model",
        "finished" if completed else "stopped early", len(result),
    )


def recheck_civitai() -> bool:
    """Forget every Civitai answer, keep the hashes, and look everything
    up again. Returns False, doing nothing, while the lookup is off.

    Runs on its own short-lived thread: stopping a running job can take as
    long as the file it is hashing, and this is called from a UI request.
    """
    import threading

    def work():
        try:
            civitai.RUNNER.stop()
            civitai.RUNNER.join()
            cache = civitai.shared_cache(CIVITAI_CACHE_PATH)
            cache.clear_results()
            cache.save()
            _start_civitai_lookup()
        except Exception:
            logger.warning("model-filter: Civitai re-check failed", exc_info=True)

    if not _civitai_enabled():
        logger.info("model-filter: Civitai lookup is disabled; nothing to re-check")
        return False
    threading.Thread(target=work, name="model-filter-civitai-recheck", daemon=True).start()
    return True


def on_before_ui():
    """Preload the arch cache, tag LoRA cards with their detected
    architecture, and reorder the checkpoint dropdown so compatible
    checkpoints sort first.

    The cache preload runs first: a synchronous ``ArchCache.load()`` plus
    ``state.STATE.seed_archs(...)`` before the host builds any card HTML
    or checkpoint dropdown, so a warm cache means the very first render is
    already correctly tagged -- the "single JSON read" warm start the spec
    promises -- without waiting for the background scan thread from
    `on_app_started`, which still runs afterwards and revalidates every
    entry. On a cold cache this is a no-op (nothing to seed), and cards
    render un-dimmed until that background scan completes; see
    `javascript/model_filter.js` for how the frontend catches up once it
    does.

    The LoRA tagging half must be order-independent: the builtin LoRA
    extension registers its extra-networks page from inside its *own*
    on_before_ui callback, and depending on load/registration order that
    callback can run before or after this one.
    `patches.install_lora_arch_tagging` covers both cases -- it tags
    whatever lora page already exists in extra_pages, and it also wraps
    register_page so a page registered later still gets tagged. See
    lib_model_filter/patches.py for the full explanation.

    The checkpoint-dropdown half has no such hazard:
    `modules_forge.main_entry.refresh_models` is a plain module-level
    function that exists at import time (not created inside another
    extension's before_ui callback), and every call site looks it up
    fresh from the module at call time -- long after all before_ui
    callbacks have finished and the UI has been built. So it does not
    matter whether our callback runs before or after any other
    extension's. See `patches.patch_refresh_models` for the full
    explanation.
    """
    try:
        cache = scan.ArchCache(CACHE_PATH)
        cache.load()
        state.STATE.seed_archs(cache.snapshot_archs())
        state.STATE.seed_hints(cache.snapshot_hints())
    except Exception:
        logger.warning("model-filter: could not preload arch cache", exc_info=True)

    try:
        # Same warm start for sub-families: seed from the on-disk Civitai
        # cache so the first render is already tagged. Also while the
        # lookup setting is off: that stops requests, not the use of
        # answers already on disk.
        state.STATE.seed_base_models(civitai.shared_cache(CIVITAI_CACHE_PATH).snapshot_base_models())
    except Exception:
        logger.warning("model-filter: could not preload Civitai cache", exc_info=True)

    try:
        from modules import ui_extra_networks

        patches.install_lora_arch_tagging(
            ui_extra_networks, state.STATE.arch_for, logger, state.STATE.subarch_for, state.STATE.source_for
        )
    except Exception:
        logger.warning("model-filter: could not install lora arch tagging", exc_info=True)

    try:
        from modules_forge import main_entry

        patches.patch_refresh_models(main_entry, _order_checkpoints, logger)
    except Exception:
        logger.warning("model-filter: could not patch refresh_models", exc_info=True)

    try:
        patches.patch_checkpoint_tiles(shared, _order_checkpoints, logger)
    except Exception:
        logger.warning("model-filter: could not patch the refiner's checkpoint list", exc_info=True)


def _order_checkpoints(titles):
    if not getattr(shared.opts, "model_filter_enabled", True):
        return list(titles)
    return patches.order_checkpoints(
        titles, _current_arch(), _arch_of_title, detect.UNKNOWN, _sub_of_title
    )


def _arch_of_title(title):
    """Resolve a checkpoint title to its detected architecture.

    Checks the cache first and falls back to a direct header read when
    the cache has nothing for this file yet -- e.g. before the first scan
    completes, or for a file added after it. That fallback is also what
    lets _current_arch() below reflect a freshly-selected checkpoint
    immediately, with no scan (or generation) required.
    """
    from modules import sd_models

    info = sd_models.get_closet_checkpoint_match(title)
    filename = getattr(info, "filename", None)
    if not filename:
        return detect.UNKNOWN
    arch = state.STATE.arch_for(filename)
    if arch == detect.UNKNOWN:
        arch = detect.detect_arch(filename)
    return arch


def _current_arch():
    """The architecture of the currently SELECTED checkpoint.

    Deliberately keyed off the selection (`shared.opts.sd_model_checkpoint`)
    rather than a value captured at model-*load* time: the host only loads
    a model -- firing `model_loaded_callback` -- at generation time, so
    tying this to that callback would leave it stuck on whatever was last
    generated until the next generation runs, silently surviving a
    checkpoint or preset change in between (and a hires-fix/refiner pass
    loading a different model mid-generation could overwrite it with the
    wrong thing). There is therefore no `on_model_loaded` callback in this
    module at all -- resolving here, fresh on every call, is what makes a
    new selection take effect with no generation needed.

    Registered with `state.STATE` as its current-arch provider (see
    `lib_model_filter/state.py`) so the state endpoint calls this fresh on
    every request -- the client already polls it every few seconds -- and
    called directly by `_order_checkpoints` above, so the endpoint and the
    checkpoint dropdown always agree on the same answer.

    Changing the preset dropdown already swaps the selected checkpoint in
    the host (`on_preset_change` chains into `checkpoint_change`, which
    sets `shared.opts.sd_model_checkpoint`), so that path keeps working
    with no extra wiring here.
    """
    title = getattr(shared.opts, "sd_model_checkpoint", None)
    if not title:
        return None
    arch = _arch_of_title(title)
    arch = None if arch == detect.UNKNOWN else arch
    # While preset and checkpoint agree, note the checkpoint as that
    # preset's own -- see _apply_preset for what this is used for.
    try:
        autopreset.remember(_PRESET_MEMORY, arch, getattr(shared.opts, "forge_preset", None), _host_presets(), title)
    except Exception:
        logger.debug("model-filter: could not note the preset's checkpoint", exc_info=True)
    return arch


# --- the UI preset following the selected checkpoint -------------------------

# Which checkpoint each preset had while the two matched, and which preset
# was last used for each architecture. Session memory only.
_PRESET_MEMORY: dict = autopreset.new_memory()


def _host_presets() -> dict:
    """``{preset name: architecture}`` for every preset in the host's "UI
    Preset" dropdown, in its order. Read fresh from the module each time:
    the host rebuilds the dictionary on every UI reload."""
    from modules_forge import main_entry

    return {name: preset.arch for name, preset in getattr(main_entry, "ALL_PRESETS", {}).items()}


def _preset_arch():
    """The architecture of the active UI preset, or None."""
    return _host_presets().get(getattr(shared.opts, "forge_preset", None))


def _remember_checkpoints(checkpoints: dict) -> None:
    """Update the host's per-preset memory (its forge_preset_models option,
    see main_entry._save_models_to_preset). Works on a copy: the host's
    options object ignores a value equal to the one it already holds, which
    a dictionary changed in place always is."""
    models = {name: dict(entry) for name, entry in (getattr(shared.opts, "forge_preset_models", None) or {}).items()}
    for name, title in checkpoints.items():
        models.setdefault(name, {})["checkpoint"] = title
    shared.opts.set("forge_preset_models", models)


def _apply_preset():
    """Click handler of the hidden button the frontend presses when the
    selected checkpoint's architecture differs from the UI preset. Returns
    an update for the host's preset dropdown; the dropdown's own change
    handler (main_entry.on_preset_change) then loads that preset exactly
    as if the user had picked it. Anything unexpected changes nothing.
    """
    try:
        if not getattr(shared.opts, "model_filter_auto_preset_switch", False):
            return gr.skip()
        plan = autopreset.plan_switch(
            _current_arch(),
            getattr(shared.opts, "forge_preset", None),
            _host_presets(),
            getattr(shared.opts, "sd_model_checkpoint", None),
            _PRESET_MEMORY,
        )
        if plan is None:
            return gr.skip()
        _remember_checkpoints(plan["checkpoints"])
        logger.info("model-filter: switching UI preset to %s to match the selected checkpoint", plan["preset"])
        return gr.update(value=plan["preset"])
    except Exception:
        logger.warning("model-filter: could not switch the UI preset", exc_info=True)
        return gr.skip()


def on_after_component(component, **kwargs):
    """Add the hidden button next to the host's preset dropdown, the
    moment that dropdown is created. An output can only be wired to a
    component from inside the same UI build, and this callback is where
    the host hands that component over."""
    if kwargs.get("elem_id") != "forge_ui_preset":
        return
    try:
        button = gr.Button("Model Filter: match preset", elem_id="model_filter_preset_apply", visible=False)
        button.click(fn=_apply_preset, inputs=[], outputs=[component], queue=False, show_progress=False)
    except Exception:
        logger.warning("model-filter: could not add the preset switch control", exc_info=True)


state.STATE.set_current_arch_provider(_current_arch)
state.STATE.set_filter_config_provider(_filter_config)
state.STATE.set_current_path_provider(_current_path)
state.STATE.set_details_provider(_civitai_details)
state.STATE.set_preset_arch_provider(_preset_arch)
state.STATE.set_override_saver(_save_overrides)
state.STATE.set_options(_read_options, _write_option)
state.STATE.set_deleter(trash.Deleter(_delete_allowed, model_roots, _in_use, _after_delete, _delete_denied))
try:
    state.STATE.set_overrides(overrides.load(OVERRIDES_PATH))
except Exception:
    logger.warning("model-filter: could not load manual overrides", exc_info=True)

script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_app_started(on_app_started)
script_callbacks.on_before_ui(on_before_ui)
script_callbacks.on_after_component(on_after_component)
