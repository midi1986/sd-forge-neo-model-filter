"""Runtime state shared between the host callbacks and the frontend."""

from __future__ import annotations

import os
from typing import Callable

from . import detect, evidence, subfamily, trash


class FilterState:
    def __init__(self) -> None:
        self.scan_complete: bool = False
        self.archs: dict[str, str] = {}
        self._current_arch_provider: Callable[[], str | None] | None = None
        # Raw Civitai ``baseModel`` strings by absolute path. Kept raw and
        # resolved on demand (see _resolved) so a change to the mapping
        # table, or to the opt-in setting, takes effect without a rescan.
        self.base_models: dict[str, str] = {}
        # Name-based guesses from the scan, {path: (subfamily, source)}.
        self.hints: dict[str, tuple[str, str]] = {}
        # What the user set by hand, {path: (arch, subfamily)}. Wins over
        # everything else, and is the only thing that can change a known
        # architecture.
        self.overrides: dict[str, tuple[str, str]] = {}
        self._details_provider: Callable[[str], dict | None] | None = None
        self._deleter: trash.Deleter | None = None
        # Models deleted in this session. The host goes on serving its
        # cached card list, so the frontend has to keep them out of it.
        self._deleted: frozenset[str] = frozenset()
        self._last_deleted: str | None = None
        self._read_options: Callable[[], dict] | None = None
        self._write_options: Callable[[str, object], bool] | None = None
        self._override_saver: Callable[[dict], None] | None = None
        # Models set by hand, or set back, since the server started. The host
        # hands out the cards it built at the start on every page load.
        self._changed_by_hand: frozenset[str] = frozenset()
        self._filter_config_provider: Callable[[], tuple] | None = None
        self._current_path_provider: Callable[[], str | None] | None = None
        self._preset_arch_provider: Callable[[], str | None] | None = None
        # True whenever no lookup job is in flight -- including "never
        # started" -- so the frontend only ever sees a false -> true
        # transition when a job that really ran has really finished.
        self.civitai_complete: bool = True
        self.civitai_done: int = 0
        self.civitai_total: int = 0
        # Bumped every time a lookup result is published. Sub-family tags
        # are baked into card HTML, so the frontend rebuilds the cards
        # whenever this changes -- which covers a partial result and a job
        # that stopped early, not only a clean finish.
        self.civitai_revision: int = 0
        # "idle" (no job yet), "running", "done", or "stopped" (ended
        # early: switched off, or Civitai unreachable). Shown to the user
        # as the progress line, so unlike civitai_complete it must tell a
        # job that gave up apart from one still working.
        self._civitai_job: str = "idle"
        # A one-line result message for the progress line (e.g. after
        # presets were written into the models' metadata files).
        self.notice: str = ""

    def set_current_arch_provider(self, provider: Callable[[], str | None] | None) -> None:
        """Install a callable that resolves the current architecture on
        demand, at snapshot() time.

        Kept as an injected callable, rather than importing `shared`/
        `sd_models` here, so this module stays host-free -- the actual
        resolution (selected checkpoint title -> file -> architecture)
        lives in scripts/model_filter.py, which owns the host imports.
        The current architecture must follow the *selected* checkpoint
        live, with no caching here: it is recomputed by calling this
        provider fresh on every snapshot(), which is what lets a
        checkpoint or preset change take effect immediately, with no
        generation required, since the client polls the state endpoint
        every few seconds.
        """
        self._current_arch_provider = provider

    def _current_arch(self) -> str | None:
        if self._current_arch_provider is None:
            return None
        try:
            arch = self._current_arch_provider()
        except Exception:
            # The provider is host-coupled (it resolves shared.opts /
            # sd_models under the hood) and may raise for reasons entirely
            # outside this module's control (e.g. mid-startup, before the
            # host's own state is ready). Degrade to "nothing selected"
            # rather than let a state-endpoint request fail.
            return None
        # Normalise "unknown" to None here, in this host-free module, so
        # every caller of snapshot() -- today's JS and any future one --
        # gets the same guarantee without having to know about the
        # detect.UNKNOWN sentinel itself. A provider that forgets this
        # normalisation (or a future one that doesn't bother) still can't
        # leak the raw string through.
        return None if arch == detect.UNKNOWN else arch

    def mark_scan_started(self) -> None:
        """Flip scan_complete back to False when a fresh scan begins (e.g.
        a Settings rescan). Leaves the existing arch map alone so cards
        keep showing their last-known tags while the new scan runs;
        set_archs() replaces both when the fresh scan finishes.

        This is what makes the false -> true transition the frontend
        watches for actually happen again after a rescan -- without it,
        scan_complete would stay stuck at True (from the previous scan)
        the whole time the new one runs, and the frontend would never see
        a transition to react to.
        """
        self.scan_complete = False
        self.notice = ""

    def seed_archs(self, mapping: dict) -> None:
        """Populate the arch map without marking the scan complete.

        Used for a synchronous warm-start load of the on-disk cache
        (see ArchCache.snapshot_archs) before the background scan thread
        has had a chance to run, so the very first render of cards and the
        checkpoint dropdown is already tagged. Deliberately does not set
        scan_complete: this data has not been revalidated against each
        file's current size/mtime, so it's a best-effort head start, not a
        substitute for the real scan (which still runs and calls
        set_archs() when it finishes).
        """
        self.archs = {os.path.abspath(k): v for k, v in mapping.items()}

    def set_archs(self, mapping: dict) -> None:
        self.archs = {os.path.abspath(k): v for k, v in mapping.items()}
        self.scan_complete = True

    # --- sub-families (Civitai) -------------------------------------------

    def set_filter_config_provider(self, provider: Callable[[], tuple] | None) -> None:
        """Install a callable returning ``(civitai_enabled, mode, compat)``,
        read fresh on every use -- injected for the same reason as the
        current-arch provider: the values live in host settings, and this
        module stays host-free.
        """
        self._filter_config_provider = provider

    def set_current_path_provider(self, provider: Callable[[], str | None] | None) -> None:
        """Install a callable returning the selected checkpoint's file
        path (or None), used to report that checkpoint's sub-family."""
        self._current_path_provider = provider

    def set_preset_arch_provider(self, provider: Callable[[], str | None] | None) -> None:
        """Install a callable returning the architecture of the active UI
        preset (or None). The frontend cannot work this out itself: the
        preset dropdown shows a preset's *name*, which since host 2.3x is
        free text and not an architecture."""
        self._preset_arch_provider = provider

    def _preset_arch(self) -> str | None:
        if self._preset_arch_provider is None:
            return None
        try:
            return self._preset_arch_provider() or None
        except Exception:
            return None

    def _filter_config(self) -> tuple[bool | None, str, dict, bool]:
        """``(civitai_enabled, mode, compat, guess_enabled)``; anything
        unreadable is "everything off", which is exactly the old
        architecture-only behaviour. A provider may return three values;
        guessing then counts as enabled.

        ``civitai_enabled`` is None, not False, when the settings could not
        be read: False only means "send nothing", and answers already on
        disk are still used."""
        disabled = (None, subfamily.DEFAULT_MODE, {}, False)
        if self._filter_config_provider is None:
            return disabled
        try:
            values = self._filter_config_provider()
            if not isinstance(values, (tuple, list)) or len(values) < 3:
                return disabled
            enabled, mode, compat = values[:3]
            guess = values[3] if len(values) > 3 else True
        except Exception:
            return disabled
        if mode not in subfamily.MODES:
            mode = subfamily.DEFAULT_MODE
        if not isinstance(compat, dict):
            compat = {}
        return bool(enabled), mode, compat, bool(guess)

    # --- name-based guesses and manual overrides -------------------------

    def seed_hints(self, mapping: dict) -> None:
        self.hints = {
            os.path.abspath(k): (v[0], v[1]) for k, v in mapping.items()
            if isinstance(v, (tuple, list)) and len(v) == 2
        }

    def set_overrides(self, mapping: dict) -> None:
        """Replace all overrides (e.g. from the saved file); entries that
        are not a known choice are dropped."""
        cleaned = {}
        for k, v in mapping.items():
            if isinstance(v, (tuple, list)) and len(v) == 2 and subfamily.is_choice(v[0], v[1]):
                cleaned[os.path.abspath(k)] = (v[0], v[1])
        self.overrides = cleaned

    def set_override(self, path: str, arch: str, sub: str) -> bool:
        """Set one model's architecture and sub-family by hand. Returns
        False, changing nothing, for anything that is not a known choice."""
        if not subfamily.is_choice(arch, sub):
            return False
        updated = dict(self.overrides)
        updated[os.path.abspath(path)] = (arch, sub)
        self.overrides = updated
        self._changed_by_hand |= {os.path.abspath(path)}
        return True

    def clear_override(self, path: str) -> None:
        updated = dict(self.overrides)
        updated.pop(os.path.abspath(path), None)
        self.overrides = updated
        self._changed_by_hand |= {os.path.abspath(path)}

    def overrides_snapshot(self) -> dict[str, tuple[str, str]]:
        return dict(self.overrides)

    def set_deleter(self, deleter: "trash.Deleter | None") -> None:
        """Without one, or while it is switched off, nothing can be
        deleted and the popup does not offer it."""
        self._deleter = deleter

    def delete_model(self, path: str, confirmed) -> list[str]:
        """See trash.Deleter.delete."""
        if self._deleter is None:
            raise trash.Refused("deleting is not available")
        key = os.path.abspath(path)
        left = self._deleter.delete(key, confirmed).left
        self._forget({key})
        text = f"Moved to the {trash.BIN_NAME}: {os.path.basename(key)}"
        if left:
            text += f" (could not be moved: {', '.join(left)})"
        self.set_notice(text, refresh_cards=False)
        return left

    def _forget(self, keys: set) -> None:
        # The manual choice and the Civitai answer are kept: they still
        # apply if the file is restored.
        self.archs = {k: v for k, v in self.archs.items() if k not in keys}
        self._deleted = self._deleted | keys

    def can_delete(self) -> bool:
        try:
            return self._deleter is not None and self._deleter.refusal() is None
        except Exception:
            return False

    def plan_many(self, texts) -> dict:
        """trash.Deleter.plan_many for the models the frontend names."""
        texts = [t for t in texts if isinstance(t, str)] if isinstance(texts, list) else []
        known = self.find_paths(texts)
        plan = self._deleter.plan_many(list(dict.fromkeys(known.values()))) if self._deleter is not None else None
        if plan is None:
            raise trash.Refused(self._refusal())
        return plan

    def _refusal(self) -> str:
        return self._deleter.refusal() if self._deleter is not None else "deleting is not available"

    def delete_many(self, items) -> dict:
        """One batch of a longer run; finish_deleting() ends the run."""
        if not self.can_delete():
            raise trash.Refused(self._refusal())
        items = [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []
        known = self.find_paths([i.get("path") for i in items])
        deleted, failed, left = [], [], []
        for item in items:
            path = known.get(item.get("path"))
            if path is None:
                failed.append({"name": os.path.basename(str(item.get("path"))), "reason": "unknown model"})
                continue
            try:
                left += self._deleter.delete(path, item.get("files"), more_follow=True).left
                deleted.append(path)
            except trash.Refused as refusal:
                failed.append({"name": os.path.basename(path), "reason": str(refusal)})
        if deleted:
            self._forget(set(deleted))
            self._last_deleted = deleted[-1]
            self.set_notice("", refresh_cards=False)  # not the last single delete's
        return {"deleted": deleted, "failed": failed, "left": left}

    def finish_deleting(self) -> int:
        path, self._last_deleted = self._last_deleted, None
        return self._deleter.finish(path) if path and self._deleter is not None else 0

    def set_options(self, read: Callable[[], dict] | None, write: Callable[[str, object], bool] | None) -> None:
        """Where the switches above the LoRA list are kept."""
        self._read_options, self._write_options = read, write

    def options(self) -> dict | None:
        """The switches' values, or None when they cannot be read."""
        try:
            values = self._read_options() if self._read_options is not None else None
            return {
                "dim": bool(values["dim"]), "last": bool(values["last"]), "hide": bool(values["hide"]),
                "mode": values["mode"] if values["mode"] in subfamily.MODES else subfamily.DEFAULT_MODE,
            } if values is not None else None
        except Exception:
            return None

    def set_option(self, name, value) -> bool:
        """Store one switch. Only the four known ones, only valid values."""
        valid = value in subfamily.MODES if name == "mode" and isinstance(value, str) else (
            name in ("dim", "last", "hide") and isinstance(value, bool)
        )
        if not valid or self._write_options is None:
            return False
        try:
            return bool(self._write_options(name, value))
        except Exception:
            return False

    def set_details_provider(self, provider: Callable[[str], dict | None] | None) -> None:
        """``provider(path)`` returns the Civitai details kept for a model
        (name, trigger words, ...) or None. Injected: they live in the
        Civitai cache, which this module does not own."""
        self._details_provider = provider

    def set_override_saver(self, saver: Callable[[dict], None] | None) -> None:
        """``saver(mapping)`` persists the overrides after each change."""
        self._override_saver = saver

    def find_path(self, text) -> str | None:
        """The known model path matching ``text``, compared without regard
        to case or separator style. This is how a card names its model:
        the host puts the full path, lower-cased, on each card
        (``data-sort-path``). Only paths this extension has seen are ever
        returned, so the endpoints cannot be pointed at arbitrary files.

        On Linux two models can differ in nothing but case. The card does
        not say which one it is then, and a wrong guess could delete the
        other one, so neither is found."""
        return self.find_paths([text]).get(text) if isinstance(text, str) else None

    def find_paths(self, texts: list) -> dict:
        """find_path for many at once: ``{text: known path}``, without the
        ones that are not known."""
        def norm(path):
            return os.path.normcase(os.path.abspath(path)).lower()

        known: dict[str, str | None] = {}
        for path in dict.fromkeys([*self.archs, *self.base_models, *self.overrides]):
            other = known.setdefault(norm(path), path)
            if other is None or os.path.normcase(other) == os.path.normcase(path) or not os.path.exists(path):
                continue  # not a second model, or one that is gone
            known[norm(path)] = None if os.path.exists(other) else path
        wanted = {t: known.get(norm(t)) for t in texts if isinstance(t, str) and t.strip()}
        return {t: p for t, p in wanted.items() if p is not None}

    def describe(self, path: str) -> dict:
        """Everything known about one model, layer by layer, for the card
        popup."""
        key = os.path.abspath(path)
        arch, sub, source = self._resolved(key)
        hint = self.hints.get(key)
        override = self.overrides.get(key)
        return {
            "arch": arch,
            "subarch": sub,
            "source": source,
            "structural_arch": self.archs.get(key, detect.UNKNOWN),
            "base_model": self.base_models.get(key),
            "hint": list(hint) if hint else None,
            "override": list(override) if override else None,
        }

    def seed_base_models(self, mapping: dict) -> None:
        """Warm-start counterpart of seed_archs: populate the base-model
        map from the on-disk cache without touching job progress."""
        self.base_models = {os.path.abspath(k): v for k, v in mapping.items()}

    def set_base_models(self, mapping: dict, completed: bool) -> None:
        """Publish a lookup result. ``completed`` is False for a partial
        result or a job that ended early: it is used and shown just the
        same, but the lookup is not reported as finished."""
        self.base_models = {os.path.abspath(k): v for k, v in mapping.items()}
        self.civitai_revision += 1
        if completed:
            self.civitai_done = self.civitai_total
            self.civitai_complete = True
            self._civitai_job = "done"

    def set_notice(self, text: str, refresh_cards: bool) -> None:
        """Show ``text`` in the progress line. ``refresh_cards`` also asks
        the frontend to rebuild the cards, through the same revision
        counter lookup results use: anything that changes what the host
        would render for a card needs that, not only Civitai results."""
        self.notice = str(text)
        if refresh_cards:
            self.civitai_revision += 1

    def mark_civitai_started(self, total: int) -> None:
        self.civitai_total = int(total)
        self.civitai_done = 0
        self.civitai_complete = False
        self._civitai_job = "running"

    def mark_civitai_stopped(self) -> None:
        """The job ended without finishing. Progress numbers are kept, so
        the user can see how far it got."""
        self._civitai_job = "stopped"

    def set_civitai_progress(self, done: int, total: int) -> None:
        self.civitai_done = int(done)
        self.civitai_total = int(total)

    def _resolved(self, path: str) -> tuple[str, str, str]:
        """``(arch, subfamily, source)`` for a model, strongest evidence
        first:

        1. a manual override ("manual") -- always applies;
        2. Civitai's base model ("civitai") -- a stored answer counts whether
           or not the lookup is switched on, since using it sends nothing,
           and never against the file's own architecture;
        3. a guess from names ("metadata" / "filename") -- when guessing
           is enabled, and only inside the SDXL family.

        ``source`` is "" when there is no sub-family.
        """
        key = os.path.abspath(path)
        override = self.overrides.get(key)
        if override is not None:
            return override[0], override[1], "manual"

        structural = self.archs.get(key, detect.UNKNOWN)
        enabled, _, _, guess = self._filter_config()
        arch, sub = structural, ""
        if enabled is not None:
            arch, sub = subfamily.resolve(structural, self.base_models.get(key))
            if sub:
                return arch, sub, "civitai"
        if guess and arch == "xl":
            hint = self.hints.get(key)
            if hint:
                return arch, hint[0], hint[1]
        return arch, "", ""

    def arch_for(self, path: str) -> str:
        """The architecture read from the file; or the one Civitai reports,
        only when that is unknown; or the one
        set by hand."""
        return self._resolved(path)[0]

    def subarch_for(self, path: str) -> str:
        """The sub-family, or "" when there is none. Switching the lookup
        off does not empty it: answers fetched earlier stay in use. The
        "Family" matching mode is what ignores sub-families."""
        return self._resolved(path)[1]

    def source_for(self, path: str) -> str:
        """Where the sub-family came from: "manual", "civitai",
        "metadata", "filename", or "" when there is none."""
        return self._resolved(path)[2]

    def snapshot(self) -> dict:
        enabled, mode, compat, _ = self._filter_config()
        subarch = None
        if self._current_path_provider is not None:
            try:
                current = self._current_path_provider()
                subarch = (self.subarch_for(current) or None) if current else None
            except Exception:
                subarch = None
        matches = subfamily.matching_subfamilies(subarch or "", mode, compat)
        return {
            "arch": self._current_arch(),
            "scan_complete": self.scan_complete,
            "subarch": subarch,
            "mode": mode,
            "matches": matches,
            "civitai_complete": self.civitai_complete,
            "civitai_done": self.civitai_done,
            "civitai_revision": self.civitai_revision,
            "civitai_status": self._civitai_job if enabled else "off",
            "civitai_total": self.civitai_total,
            "notice": self.notice,
            "can_delete": self.can_delete(),
            "options": self.options(),
            "deleted": sorted(p for p in self._deleted if not os.path.exists(p)),
            "preset_arch": self._preset_arch(),
            "manual": {path: list(self._resolved(path)) for path in sorted(self._changed_by_hand)},
        }


STATE = FilterState()


def register_routes(app, target: "FilterState | None" = None) -> None:
    """Add this extension's endpoints to the host's FastAPI app.

    ``target`` is the state they serve; it defaults to the module
    singleton and exists so tests can use their own.
    """
    current = target if target is not None else STATE

    @app.get("/sd-forge-model-filter/state")
    def _model_filter_state():
        return current.snapshot()

    @app.get("/sd-forge-model-filter/info")
    def _model_filter_info(path: str = ""):
        """Everything known about one model, for the card popup."""
        known = current.find_path(path)
        if known is None:
            return {"found": False}
        result = {"found": True, **current.describe(known)}
        result["evidence"] = evidence.explain(known, result)
        details = None
        if current._details_provider is not None:
            try:
                details = current._details_provider(known)
            except Exception:
                details = None
        result["details"] = details if isinstance(details, dict) else None
        try:
            result["delete"] = current._deleter.plan(known) if current._deleter is not None else None
        except Exception:
            result["delete"] = None
        result["choices"] = [[arch, sub, evidence.arch_name(arch)] for arch, sub in subfamily.choices()]
        return result

    @app.post("/sd-forge-model-filter/options")
    def _model_filter_options(payload: dict):
        """Change one of the switches above the LoRA list."""
        if not isinstance(payload, dict):
            return {"ok": False}
        return {"ok": current.set_option(payload.get("name"), payload.get("value"))}

    @app.post("/sd-forge-model-filter/delete")
    def _model_filter_delete(payload: dict):
        """Move one model and its side files to the bin. ``files``
        must be the list the user was shown and confirmed."""
        if not isinstance(payload, dict):
            return {"ok": False, "error": "bad request"}
        known = current.find_path(payload.get("path"))
        if known is None:
            return {"ok": False, "error": "unknown model"}
        try:
            return {"ok": True, "left": current.delete_model(known, payload.get("files"))}
        except trash.Refused as refusal:
            return {"ok": False, "error": str(refusal)}
        except Exception:
            return {"ok": False, "error": "something went wrong; check whether the file is still there"}

    def _bulk(action):
        try:
            return {"ok": True, **action()}
        except trash.Refused as refusal:
            return {"ok": False, "error": str(refusal)}
        except Exception:
            return {"ok": False, "error": "something went wrong; check which files are still there"}

    @app.post("/sd-forge-model-filter/delete-plan")
    def _model_filter_delete_plan(payload: dict):
        """What deleting these models would do. Changes nothing."""
        return _bulk(lambda: current.plan_many(payload.get("paths")))

    @app.post("/sd-forge-model-filter/delete-many")
    def _model_filter_delete_many(payload: dict):
        """Delete one batch: ``items`` as returned by delete-plan."""
        return _bulk(lambda: current.delete_many(payload.get("items")))

    @app.post("/sd-forge-model-filter/delete-finish")
    def _model_filter_delete_finish(payload: dict):
        """End a run of batches: remove empty folders, update the host."""
        return _bulk(lambda: {"folders": current.finish_deleting()})

    @app.post("/sd-forge-model-filter/override")
    def _model_filter_override(payload: dict):
        """Set (or, with an empty ``arch``, clear) one model's manual
        choice. Accepts only a path this extension already knows and a
        value from subfamily.choices(); writes only this extension's own
        overrides file."""
        if not isinstance(payload, dict):
            return {"ok": False, "error": "bad request"}
        known = current.find_path(payload.get("path"))
        if known is None:
            return {"ok": False, "error": "unknown model"}
        arch, sub = payload.get("arch"), payload.get("sub")
        if not arch:
            current.clear_override(known)
        elif not current.set_override(known, arch, sub):
            return {"ok": False, "error": "not a valid choice"}
        if current._override_saver is not None:
            try:
                current._override_saver(current.overrides_snapshot())
            except Exception:
                # Still applied for this session; it just will not
                # survive a restart.
                pass
        return {"ok": True, **current.describe(known)}
