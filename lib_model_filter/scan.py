"""Architecture cache and background scanning."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from typing import Callable

from . import detect, trash


logger = logging.getLogger("model-filter")


def _stat(file_path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(file_path)
    except OSError:
        return None
    return int(info.st_size), int(info.st_mtime)


_NOT_GIVEN = object()


class ArchCache:
    """Maps absolute path -> architecture, invalidated on size/mtime change."""

    def __init__(self, cache_path: str):
        self.cache_path = cache_path
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            try:
                with open(self.cache_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self._entries = {k: v for k, v in data.items() if isinstance(v, dict)}
            except (OSError, ValueError):
                self._entries = {}

    def save(self) -> None:
        with self._lock:
            snapshot = dict(self._entries)
        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.cache_path))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(snapshot, f)
                os.replace(tmp, self.cache_path)
            except OSError:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except OSError:
            pass

    def get(self, file_path: str) -> str | None:
        with self._lock:
            entry = self._entries.get(os.path.abspath(file_path))
            if not entry:
                return None
        current = _stat(file_path)
        if current is None or [current[0], current[1]] != [entry.get("size"), entry.get("mtime")]:
            return None
        arch = entry.get("arch")
        return arch if isinstance(arch, str) else None

    def put(self, file_path: str, arch: str, hint=_NOT_GIVEN) -> None:
        """Record a file's architecture and, when given, its name-based
        sub-family guess (``(subfamily, source)`` or None for "looked,
        nothing found"). An entry stored without ``hint`` is how a cache
        from before hints existed looks; has_hint() is False for it and
        the next scan reads the file once more to fill it in.
        """
        current = _stat(file_path)
        if current is None:
            return
        entry = {"arch": arch, "size": current[0], "mtime": current[1]}
        if hint is not _NOT_GIVEN:
            entry["hint"] = list(hint) if hint else None
        with self._lock:
            self._entries[os.path.abspath(file_path)] = entry

    def has_hint(self, file_path: str) -> bool:
        """Whether the entry records a hint lookup at all (even an empty
        one). Only meaningful right after a successful get()."""
        with self._lock:
            entry = self._entries.get(os.path.abspath(file_path))
            return bool(entry) and "hint" in entry

    def snapshot_hints(self) -> dict[str, tuple[str, str]]:
        """``{path: (subfamily, source)}`` for every entry with a guess,
        with no size/mtime revalidation (same contract as snapshot_archs)."""
        with self._lock:
            return {
                path: (entry["hint"][0], entry["hint"][1])
                for path, entry in self._entries.items()
                if isinstance(entry.get("hint"), list) and len(entry["hint"]) == 2
                and all(isinstance(part, str) for part in entry["hint"])
            }

    def snapshot_archs(self) -> dict[str, str]:
        """Return {path: arch} for every entry currently loaded, with no
        size/mtime revalidation against disk.

        Used for a synchronous warm-start: on_before_ui calls load() then
        this method to seed the shared state before the host builds any
        card HTML or the checkpoint dropdown, so the very first render is
        already tagged whenever a cache file exists -- without waiting for
        the background scan thread, which still runs afterwards and
        revalidates every entry (a stale entry for a changed file is
        corrected there, via get()'s own size/mtime check).
        """
        with self._lock:
            return {
                path: entry["arch"]
                for path, entry in self._entries.items()
                if isinstance(entry.get("arch"), str)
            }


def iter_model_files(roots: list[str]) -> list[str]:
    found: list[str] = []
    for root in roots:
        for dirpath, folders, filenames in os.walk(root):
            folders[:] = [f for f in folders if not trash.is_trash(f)]
            for name in filenames:
                if name.endswith(".safetensors"):
                    found.append(os.path.join(dirpath, name))
    return found


def scan(roots: list[str], cache: ArchCache, *, on_done: Callable[[dict], None] | None = None) -> dict[str, str]:
    """Classify every model under roots, using and refreshing the cache."""
    cache.load()
    result: dict[str, str] = {}
    for path in iter_model_files(roots):
        arch = cache.get(path)
        if arch is None or not cache.has_hint(path):
            arch, hint = detect.detect_model(path)
            if arch != detect.UNKNOWN:
                cache.put(path, arch, hint)
        result[os.path.abspath(path)] = arch
    cache.save()
    if on_done is not None:
        try:
            on_done(result)
        except Exception:
            logger.exception("on_done callback raised")
    return result


def start_background_scan(roots: list[str], cache: ArchCache, *, on_done: Callable[[dict], None] | None = None) -> threading.Thread:
    thread = threading.Thread(
        target=scan, args=(roots, cache), kwargs={"on_done": on_done},
        name="model-filter-scan", daemon=True,
    )
    thread.start()
    return thread
