"""Civitai base-model lookup: hashing, the by-hash request, and its cache.

Imports nothing from the host WebUI. The only thing ever sent out is a
file's SHA-256, to Civitai's public by-hash endpoint, and only when the
caller (scripts/model_filter.py) has the opt-in setting switched on.

The network call is injected (``fetch``) everywhere it is used, so the
unit tests never touch the network.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import urllib.error
import urllib.request

logger = logging.getLogger("model-filter")

API_URL = "https://civitai.com/api/v1/model-versions/by-hash/"
USER_AGENT = "sd-forge-model-filter"

FOUND = "found"
NOT_FOUND = "not_found"


class LookupUnavailable(Exception):
    """Civitai could not be asked right now.

    Distinct from "Civitai does not know this file": that is a definite
    answer and is cached, whereas this must never be, or one offline
    session would permanently mark the whole library as unknown.
    """

    def __init__(self, message: str = "", *, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited


def sha256_file(path: str, *, chunk_size: int = 1 << 20) -> str | None:
    """Lower-case hex SHA-256 of the whole file, or None if unreadable."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


# A safetensors header larger than this is not one we will trust the
# length prefix of.
_MAX_HEADER_BYTES = 100 * 1024 * 1024


def data_sha256_file(path: str, *, chunk_size: int = 1 << 20) -> str | None:
    """SHA-256 of a safetensors file's tensor data only: everything after
    the length prefix and the JSON header.

    Editing a model's embedded metadata (which several tools do) changes
    the whole-file hash but not this one, and Civitai indexes both, so
    this is the second thing to ask about when the whole-file hash is
    unknown. It is the same hash the host calls the "addnet" hash.
    Returns None for anything that is not a plausible safetensors file.
    """
    digest = hashlib.sha256()
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            prefix = f.read(8)
            if len(prefix) < 8:
                return None
            header_size = int.from_bytes(prefix, "little")
            if header_size <= 0 or header_size > _MAX_HEADER_BYTES or 8 + header_size > size:
                return None
            f.seek(8 + header_size)
            while True:
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def sidecar_base_model(path: str) -> str | None:
    """The ``baseModel`` recorded in a ``<name>.civitai.info`` file next
    to the model, or None. Such a file is a saved copy of the very
    response the lookup would fetch, so it spares both the hash and the
    request. Never raises.
    """
    sidecar = os.path.splitext(path)[0] + ".civitai.info"
    try:
        with open(sidecar, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("baseModel")
    if isinstance(value, str) and value.strip():
        return value
    return None


def http_fetch(url: str, *, timeout: float = 20.0) -> tuple[int, bytes]:
    """GET ``url`` and return ``(status, body)``.

    An HTTP error status is returned, not raised, so the caller can tell
    404 (a real answer) from 429 and 5xx. Connection-level failures raise
    OSError (urllib's URLError is a subclass).
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, b""


_MAX_TRAINED_WORDS = 40
_MAX_TEXT = 300


def _details_from(data: dict) -> dict:
    """The few fields of a model-version response worth keeping for the
    card popup. Anything missing or wrongly typed is simply left out."""
    details: dict = {}
    if isinstance(data.get("modelId"), int):
        details["model_id"] = data["modelId"]
    if isinstance(data.get("id"), int):
        details["version_id"] = data["id"]
    model = data.get("model")
    if isinstance(model, dict) and isinstance(model.get("name"), str) and model["name"].strip():
        details["model_name"] = model["name"].strip()[:_MAX_TEXT]
    if isinstance(data.get("name"), str) and data["name"].strip():
        details["version_name"] = data["name"].strip()[:_MAX_TEXT]
    words = data.get("trainedWords")
    if isinstance(words, list):
        cleaned = [w.strip()[:_MAX_TEXT] for w in words if isinstance(w, str) and w.strip()]
        if cleaned:
            details["trained_words"] = cleaned[:_MAX_TRAINED_WORDS]
    return details


def lookup_details(sha256: str, fetch) -> tuple[str, str | None, dict]:
    """Ask Civitai which model version a hash belongs to.

    Returns ``("found", base_model, details)`` or ``("not_found", None,
    {})``; raises LookupUnavailable for anything that is not a definite
    answer.
    """
    try:
        status, body = fetch(API_URL + sha256)
    except Exception as err:
        raise LookupUnavailable(str(err)) from err

    if status == 404:
        return NOT_FOUND, None, {}
    if status == 429:
        raise LookupUnavailable("rate limited", rate_limited=True)
    if status != 200:
        raise LookupUnavailable(f"HTTP {status}")

    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as err:
        raise LookupUnavailable("unreadable response") from err
    if not isinstance(data, dict):
        raise LookupUnavailable("unexpected response shape")

    base_model = data.get("baseModel")
    if isinstance(base_model, str) and base_model.strip():
        return FOUND, base_model, _details_from(data)
    # A 200 only counts as "Civitai has this file but names no base model"
    # when it at least looks like a model version. A captive portal or a
    # proxy's error page can also be JSON with status 200, and remembering
    # that as "not on Civitai" would stick until a manual re-check.
    if isinstance(data.get("id"), int):
        return NOT_FOUND, None, {}
    raise LookupUnavailable("response is not a model version")


def lookup(sha256: str, fetch) -> tuple[str, str | None]:
    """lookup_details without the details."""
    status, base_model, _ = lookup_details(sha256, fetch)
    return status, base_model


class CivitaiCache:
    """Maps absolute path -> hash and lookup result, invalidated on
    size/mtime change.

    Kept in its own file, separate from the architecture cache, because
    the two have very different costs: an architecture is re-derived from
    a file header in milliseconds, while a hash means reading the whole
    file. The Settings rescan deletes the architecture cache and must
    leave this one alone.
    """

    def __init__(self, cache_path: str):
        self.cache_path = cache_path
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()

    @staticmethod
    def stat_of(path: str) -> tuple[int, int] | None:
        try:
            info = os.stat(path)
        except OSError:
            return None
        return int(info.st_size), int(info.st_mtime)

    def load(self) -> None:
        with self._lock:
            try:
                with open(self.cache_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self._entries = {k: v for k, v in data.items() if isinstance(v, dict)}
                else:
                    self._entries = {}
            except (OSError, ValueError, RecursionError):
                self._entries = {}

    def save(self) -> None:
        with self._lock:
            snapshot = {k: dict(v) for k, v in self._entries.items()}
        try:
            folder = os.path.dirname(self.cache_path)
            os.makedirs(folder, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=folder)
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

    def entry(self, path: str) -> dict | None:
        """A copy of the entry for ``path``, or None when there is none or
        the file has changed since it was written."""
        current = self.stat_of(path)
        if current is None:
            return None
        with self._lock:
            entry = self._entries.get(os.path.abspath(path))
            if not entry:
                return None
            if [entry.get("size"), entry.get("mtime")] != [current[0], current[1]]:
                return None
            return dict(entry)

    def _fresh_or_existing(self, key: str, current: tuple[int, int]) -> dict:
        # Caller holds the lock. An entry written for a different version
        # of the file is discarded, never merged into.
        entry = self._entries.get(key)
        if not entry or [entry.get("size"), entry.get("mtime")] != [current[0], current[1]]:
            entry = {"size": current[0], "mtime": current[1]}
            self._entries[key] = entry
        return entry

    def put_hash(self, path: str, sha256: str, stat: tuple[int, int] | None = None) -> None:
        """Record a file's hash.

        ``stat`` is the file's size/mtime from *before* it was hashed. If
        the file has changed since, nothing is stored: the hash is of
        bytes that are gone, and filing it under the new file would make
        the next run look the new file up under the old file's hash.
        """
        current = self.stat_of(path)
        if current is None:
            return
        if stat is not None and (int(stat[0]), int(stat[1])) != current:
            return
        with self._lock:
            self._fresh_or_existing(os.path.abspath(path), current)["sha256"] = sha256

    def put_data_hash(self, path: str, data_sha256: str, stat: tuple[int, int] | None = None) -> None:
        """Record the header-less hash; same ``stat`` rule as put_hash."""
        current = self.stat_of(path)
        if current is None:
            return
        if stat is not None and (int(stat[0]), int(stat[1])) != current:
            return
        with self._lock:
            self._fresh_or_existing(os.path.abspath(path), current)["data_sha256"] = data_sha256

    def mark_data_checked(self, path: str, stat: tuple[int, int] | None = None) -> None:
        """Remember that the header-less hash has been tried too, so a
        file Civitai really does not know is not asked about again."""
        current = self.stat_of(path)
        if current is None:
            return
        if stat is not None and (int(stat[0]), int(stat[1])) != current:
            return
        with self._lock:
            self._fresh_or_existing(os.path.abspath(path), current)["data_checked"] = True

    def put_result(self, path: str, status: str, base_model: str | None, stat: tuple[int, int] | None = None,
                   *, details: dict | None = None, via: str | None = None) -> None:
        """Record a lookup result.

        ``stat`` is the file's size/mtime as it was when the hash was
        taken. If the file has changed since, nothing is stored: the
        answer belongs to a file that no longer exists.

        ``details`` (model name, trigger words, ...) and ``via`` ("sha256",
        "data" or "sidecar": how the answer was found) are stored when
        given. A found entry *without* a ``details`` key is how a cache
        written by an older version looks, and is refreshed once.
        """
        current = self.stat_of(path)
        if current is None:
            return
        if stat is not None and (int(stat[0]), int(stat[1])) != current:
            return
        with self._lock:
            entry = self._fresh_or_existing(os.path.abspath(path), current)
            entry["status"] = status
            if isinstance(base_model, str):
                entry["base_model"] = base_model
            else:
                entry.pop("base_model", None)
            if isinstance(details, dict):
                entry["details"] = details
            else:
                entry.pop("details", None)
            if isinstance(via, str):
                entry["via"] = via
            else:
                entry.pop("via", None)

    def clear_results(self) -> None:
        """Forget every lookup result but keep the hashes, so a re-check
        costs requests only."""
        with self._lock:
            for entry in self._entries.values():
                for key in ("status", "base_model", "details", "via", "data_checked"):
                    entry.pop(key, None)

    def snapshot_base_models(self) -> dict[str, str]:
        """``{path: base_model}`` for every found entry, with no
        size/mtime revalidation -- the warm-start counterpart of
        ArchCache.snapshot_archs."""
        with self._lock:
            return {
                path: entry["base_model"]
                for path, entry in self._entries.items()
                if entry.get("status") == FOUND and isinstance(entry.get("base_model"), str)
            }


# --- background job -------------------------------------------------------

# Seconds between requests. Civitai publishes no limit for this endpoint;
# one request a second is far below anything that has been observed to
# trigger a 429, and hashing dominates the run time anyway.
REQUEST_INTERVAL = 1.0
# Consecutive failed lookups after which the job gives up for the session.
MAX_CONSECUTIVE_FAILURES = 5
# Results stored between cache saves, so closing the WebUI mid-run loses
# at most this many lookups (hashes included) and the next start resumes.
SAVE_EVERY = 25
# ...and at least this often (seconds) whenever anything is unsaved. The
# count alone is not enough: in the checkpoint phase 25 results can be
# well over 100 GB of hashing, and a hash whose request failed has no
# result to count at all.
SAVE_INTERVAL = 30.0
# Seconds to wait after an HTTP 429 before retrying the same file once.
RATE_LIMIT_WAIT = 60.0


def _call(callback, *args) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        logger.exception("model-filter: civitai callback raised")


def _hash_for(path: str, cache: CivitaiCache, known_hash) -> str | None:
    entry = cache.entry(path)
    cached = entry.get("sha256") if entry else None
    if isinstance(cached, str) and cached:
        return cached
    if known_hash is not None:
        try:
            known = known_hash(path)
        except Exception:
            known = None
        if isinstance(known, str) and known:
            return known.lower()
    return sha256_file(path)


def _lookup_with_retry(sha256: str, fetch, sleep) -> tuple[str, str | None, dict]:
    try:
        return lookup_details(sha256, fetch)
    except LookupUnavailable as err:
        if not err.rate_limited:
            raise
    sleep(RATE_LIMIT_WAIT)
    return lookup_details(sha256, fetch)


class _Outcome:
    """What processing one file did, for run_lookup's bookkeeping."""

    def __init__(self) -> None:
        self.stored = False      # a result (or a "checked" flag) was stored
        self.dirty = False       # anything at all was stored, hashes included
        self.failure = None      # True: a request failed; False: one succeeded
        self.stopped = False     # gave up before a request because asked to stop


def _data_hash_for(path: str, cache: CivitaiCache) -> str | None:
    entry = cache.entry(path)
    cached = entry.get("data_sha256") if entry else None
    if isinstance(cached, str) and cached:
        return cached
    return data_sha256_file(path)


def _process(path: str, cache: CivitaiCache, fetch, known_hash, sleep, stopping) -> _Outcome:
    """Bring one file's cache entry up to date. Cheapest source first:
    what is cached, a ``.civitai.info`` sidecar, the whole-file hash, and
    finally -- only when Civitai does not know that one -- the header-less
    hash. A definite answer is cached; a failed request never is.
    """
    out = _Outcome()
    entry = cache.entry(path) or {}
    status = entry.get("status")

    if status == FOUND and ("details" in entry or entry.get("via") == "sidecar"):
        return out
    if status == NOT_FOUND and entry.get("data_checked"):
        return out

    stat = cache.stat_of(path)
    if stat is None:
        return out  # deleted since it was listed

    if status != NOT_FOUND:
        sidecar = sidecar_base_model(path)
        if sidecar is not None:
            cache.put_result(path, FOUND, sidecar, stat=stat, via="sidecar")
            out.stored = out.dirty = True
            return out

    if status != NOT_FOUND:
        # New file, or a found entry from before details were kept.
        sha256 = _hash_for(path, cache, known_hash)
        if sha256 is None:
            return out
        # `stat` predates the hash, so a file replaced while it was being
        # hashed stores nothing here.
        cache.put_hash(path, sha256, stat=stat)
        out.dirty = True
        # Hashing a large file takes long enough for the setting to be
        # switched off meanwhile. Check again before the one thing that
        # leaves the machine.
        if stopping():
            out.stopped = True
            return out
        try:
            result, base_model, details = _lookup_with_retry(sha256, fetch, sleep)
        except LookupUnavailable:
            out.failure = True
            sleep(REQUEST_INTERVAL)
            return out
        out.failure = False
        sleep(REQUEST_INTERVAL)
        if result == FOUND:
            cache.put_result(path, FOUND, base_model, stat=stat, details=details, via="sha256")
            out.stored = True
            return out
        if status == FOUND:
            # Known before, gone now (the model was removed from Civitai).
            # What it was trained on has not changed: keep the answer, and
            # record empty details so this is not asked on every start.
            cache.put_result(path, FOUND, entry.get("base_model"), stat=stat, details={}, via=entry.get("via"))
            out.stored = True
            return out
        cache.put_result(path, NOT_FOUND, None, stat=stat)
        out.stored = True

    # Second chance: the hash of the tensor data alone.
    data_sha256 = _data_hash_for(path, cache)
    if data_sha256 is None:
        cache.mark_data_checked(path, stat=stat)
        out.stored = out.dirty = True
        return out
    cache.put_data_hash(path, data_sha256, stat=stat)
    out.dirty = True
    if stopping():
        out.stopped = True
        return out
    try:
        result, base_model, details = _lookup_with_retry(data_sha256, fetch, sleep)
    except LookupUnavailable:
        out.failure = True
        sleep(REQUEST_INTERVAL)
        return out
    out.failure = False
    sleep(REQUEST_INTERVAL)
    if result == FOUND:
        cache.put_result(path, FOUND, base_model, stat=stat, details=details, via="data")
    else:
        cache.mark_data_checked(path, stat=stat)
    out.stored = True
    return out


def run_lookup(paths, cache: CivitaiCache, *, fetch=http_fetch, known_hash=None,
               sleep=None, should_stop=None, on_progress=None, on_done=None,
               clock=None) -> dict[str, str]:
    """Resolve the Civitai base model of every file in ``paths``.

    See _process for what happens per file. Returns ``{abspath:
    base_model}`` for every found entry in the cache.
    ``on_done(result, completed)`` receives the same mapping; ``completed``
    is False when the job ended early (stopped, or Civitai unreachable).
    """
    import time
    if sleep is None:
        sleep = time.sleep
    if clock is None:
        clock = time.monotonic

    def stopping() -> bool:
        return should_stop is not None and bool(should_stop())

    paths = list(paths)
    total = len(paths)
    failures = 0
    unsaved = 0          # results stored since the last save
    dirty = False        # anything at all stored since the last save
    last_save = clock()
    completed = True

    for index, path in enumerate(paths):
        if stopping():
            completed = False
            break

        out = _process(path, cache, fetch, known_hash, sleep, stopping)
        if out.failure is True:
            failures += 1
        elif out.failure is False:
            failures = 0
        if out.stored:
            unsaved += 1
        if out.stored or out.dirty:
            dirty = True
        if dirty and (unsaved >= SAVE_EVERY or clock() - last_save >= SAVE_INTERVAL):
            cache.save()
            unsaved = 0
            dirty = False
            last_save = clock()

        if out.stopped:
            completed = False
            break

        if failures >= MAX_CONSECUTIVE_FAILURES:
            logger.warning(
                "model-filter: Civitai unreachable %d times in a row; "
                "stopping the lookup until the next start, rescan or re-check", failures,
            )
            completed = False
            break

        _call(on_progress, index + 1, total)

    cache.save()
    result = cache.snapshot_base_models()
    _call(on_done, result, completed)
    return result


class LookupRunner:
    """Runs at most one lookup job at a time on a daemon thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self, paths, cache: CivitaiCache, **kwargs) -> bool:
        """Start a job. Returns False, starting nothing, when one is
        already running."""
        with self._lock:
            if self.running:
                return False
            stop = threading.Event()
            self._stop = stop
            extra_stop = kwargs.pop("should_stop", None)

            def should_stop() -> bool:
                if stop.is_set():
                    return True
                return bool(extra_stop()) if extra_stop is not None else False

            # Event.wait as the sleep makes stop() cut a throttle or a
            # rate-limit wait short instead of sitting through it.
            kwargs.setdefault("sleep", stop.wait)

            def target() -> None:
                try:
                    run_lookup(paths, cache, should_stop=should_stop, **kwargs)
                except Exception:
                    logger.exception("model-filter: civitai lookup job failed")

            self._thread = threading.Thread(target=target, name="model-filter-civitai", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)


# --- process-wide singletons ------------------------------------------------
#
# The host re-executes scripts/model_filter.py on every UI reload, but this
# package stays imported (the same reason state.STATE survives a reload). A
# lookup job can run for a long time, so one started before a reload is
# normally still running after it. Keeping the runner and the cache here,
# not in the script, means the reloaded script sees that job as running
# instead of starting a second one over the same files, and both write
# through one cache object instead of overwriting each other's saves.

_SHARED_CACHES: dict[str, CivitaiCache] = {}
_SHARED_CACHES_LOCK = threading.Lock()


def shared_cache(cache_path: str) -> CivitaiCache:
    """The one CivitaiCache for ``cache_path``, loaded from disk the first
    time it is asked for and never reloaded after that."""
    key = os.path.abspath(cache_path)
    with _SHARED_CACHES_LOCK:
        cache = _SHARED_CACHES.get(key)
        if cache is None:
            cache = CivitaiCache(key)
            cache.load()
            _SHARED_CACHES[key] = cache
        return cache


RUNNER = LookupRunner()
