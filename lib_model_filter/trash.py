"""Deleting a model: the file and its side files, to the Recycle Bin on
Windows and to the trash on Linux.

Rules, each with a test. Before loosening one, break it on purpose
and make sure that its test fails:

- Never a permanent delete. Windows silently deletes for good what the
  Recycle Bin cannot take (bin switched off, file larger than the bin,
  network or removable drive), so that is checked first and refused.
- Only a model file inside the model folders, only while the setting is
  on, and only the exact list of files the user confirmed.
- Side files come from a fixed list of names, never from a wildcard:
  "a.safetensors" must not take "a.b.png" from "a.b.safetensors" along.
- The Linux trash follows the freedesktop.org specification. A file is
  only ever renamed within its own drive, never copied and deleted, and
  never onto a name that is taken.
- On Linux "A.safetensors" and "a.safetensors" are different models, and
  so are their side files: names are compared with os.path.normcase.
- What lies in a trash folder is not a model, even if that trash folder is
  inside a model folder (a drive mounted there).
- Windows makes room in a full bin by erasing its oldest items for good,
  so what is already in it counts: a long run of deletes must not push
  out its own first files.
- A folder is only removed when it is empty (or holds nothing but
  Explorer's own files), and never a model folder itself.
- The model goes first. If it cannot be moved (usually: in use), its side
  files are left alone.

Imports nothing from the host.
"""

from __future__ import annotations

import datetime
import itertools
import logging
import os
import re
import shutil
import stat
import sys
import urllib.parse
from typing import Callable, NamedTuple

logger = logging.getLogger("model-filter")

MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin")
_PREVIEW_EXTENSIONS = ("png", "jpg", "jpeg", "webp", "jxl", "avif", "heif", "gif", "mp4", "webm")
SIDE_SUFFIXES = (
    ".json", ".civitai.info", ".txt", ".description.txt",
    *(f".{ext}" for ext in _PREVIEW_EXTENSIONS),
    *(f".preview.{ext}" for ext in _PREVIEW_EXTENSIONS),
)


BIN_NAME = "Recycle Bin" if sys.platform == "win32" else "trash"

# What Explorer leaves in folders by itself. A folder holding only these
# looks empty to the user.
_EXPLORER_FILES = {"desktop.ini", "thumbs.db"}


class Deleted(NamedTuple):
    left: list[str]  # side files that could not be moved
    folders: int  # folders removed because they were empty then


class Refused(Exception):
    """Nothing was deleted; the message says why, for the user."""


def files_of(model_path: str) -> list[str]:
    """The model file, then the side files that belong to it alone."""
    folder, name = os.path.split(os.path.abspath(model_path))
    stem = os.path.normcase(os.path.splitext(name)[0])
    entries = sorted(e.name for e in os.scandir(folder) if e.is_file())
    others = [
        os.path.normcase(os.path.splitext(e)[0]) for e in entries
        if os.path.normcase(e) != os.path.normcase(name) and e.lower().endswith(MODEL_EXTENSIONS)
    ]
    result = [os.path.join(folder, name)]
    if stem in others:
        return result  # "a.ckpt" next to "a.safetensors" still needs them
    wanted = {stem + suffix for suffix in SIDE_SUFFIXES}
    for entry in entries:
        low = os.path.normcase(entry)
        if low in wanted and not any(len(o) > len(stem) and low.startswith(o + ".") for o in others):
            result.append(os.path.join(folder, entry))
    return result


def _bin_usage(root: str) -> int:
    """Bytes in the Recycle Bin of the drive ``root`` ("D:\\")."""
    import ctypes

    class SHQUERYRBINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint32), ("i64Size", ctypes.c_int64), ("i64NumItems", ctypes.c_int64)]

    info = SHQUERYRBINFO(ctypes.sizeof(SHQUERYRBINFO))
    if ctypes.windll.shell32.SHQueryRecycleBinW(ctypes.c_wchar_p(root), ctypes.byref(info)):
        raise OSError("SHQueryRecycleBin failed")
    return info.i64Size


def recycle_problem(path: str, size: int) -> str | None:
    """Why the Recycle Bin would not take ``size`` bytes from the drive of
    ``path``, or None if it will. Anything that cannot be determined
    counts as a problem."""
    try:
        import ctypes
        import winreg

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        root = ctypes.create_unicode_buffer(1024)
        volume = ctypes.create_unicode_buffer(64)
        folder = os.path.realpath(os.path.dirname(path))
        if not kernel32.GetVolumePathNameW(ctypes.c_wchar_p(folder), root, 1024):
            return "its drive could not be identified"
        if kernel32.GetDriveTypeW(root) != 3:  # DRIVE_FIXED
            return "its drive has no Recycle Bin"
        if not kernel32.GetVolumeNameForVolumeMountPointW(root, volume, 64):
            return "its drive could not be identified"

        def value(hive, key, name):
            try:
                with winreg.OpenKey(hive, key) as handle:
                    return winreg.QueryValueEx(handle, name)[0]
            except FileNotFoundError:
                return None

        policy = r"Software\Microsoft\Windows\CurrentVersion\Policies\Explorer"
        if any(value(h, policy, "NoRecycleFiles") for h in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)):
            return "the Recycle Bin is switched off on this computer"
        guid = volume.value[volume.value.index("{"):volume.value.index("}") + 1]
        settings = r"Software\Microsoft\Windows\CurrentVersion\Explorer\BitBucket\Volume" + "\\" + guid
        if value(winreg.HKEY_CURRENT_USER, settings, "NukeOnDelete"):
            return "the Recycle Bin is switched off for its drive"
        capacity = value(winreg.HKEY_CURRENT_USER, settings, "MaxCapacity")  # MB
        # Not stored until the bin is first used; Windows' default is a
        # little above 5% of the drive.
        limit = capacity * 1024 * 1024 if capacity is not None else shutil.disk_usage(root.value).total // 20
        if size >= limit:
            return "it is too large for the Recycle Bin of its drive"
        if size + _bin_usage(root.value) >= limit:
            return "the Recycle Bin of its drive is too full; empty it first"
    except Exception:
        return "the Recycle Bin could not be checked"
    return None


def send_to_recycle_bin(paths: list[str]) -> None:
    """Windows only. Raises OSError when anything was not moved."""
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
            ("pFrom", ctypes.c_void_p), ("pTo", ctypes.c_void_p),
            ("fFlags", wintypes.WORD), ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    # NUL after every path and one more at the end; absolute paths only,
    # since a relative one would be deleted for good.
    names = ctypes.create_unicode_buffer("\0".join(os.path.abspath(p) for p in paths) + "\0")
    operation = SHFILEOPSTRUCTW()
    operation.wFunc = 3  # FO_DELETE
    operation.pFrom = ctypes.cast(names, ctypes.c_void_p)
    # FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI, and
    # FOF_WANTNUKEWARNING: should Windows want to delete for good after
    # all, it asks instead of doing it.
    operation.fFlags = 0x0040 | 0x0010 | 0x0004 | 0x0400 | 0x4000
    code = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if code or operation.fAnyOperationsAborted or any(os.path.exists(p) for p in paths):
        raise OSError(f"SHFileOperation returned {code}")


def is_trash(folder_name: str) -> bool:
    low = folder_name.lower()
    return low == ".trash" or low.startswith(".trash-")


def _volume(folder: str) -> tuple[int, str]:
    """Files can be renamed between two folders only if this is the same
    for both. The device number alone does not tell: a bind mount (every
    Docker volume) shares it with the drive it comes from."""
    real = os.path.realpath(folder)
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as file:
        mounts = [re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split(" ")[4]) for line in file]
    return os.stat(real).st_dev, max((m for m in mounts if (real + "/").startswith(m.rstrip("/") + "/")), key=len)


def _existing(folder: str) -> str:
    while not os.path.lexists(folder):
        folder = os.path.dirname(folder)
    return folder


def _usable(trash: str) -> bool:
    """Whether files can be put there, creating it if need be."""
    for folder in (trash, os.path.join(trash, "files"), os.path.join(trash, "info")):
        found = _existing(folder)
        if os.path.islink(found) or not os.path.isdir(found) or not os.access(found, os.W_OK | os.X_OK):
            return False
    return True


def _find_trash(path: str) -> tuple[str, str | None] | None:
    """(trash folder, the folder its entries are relative to) for a file
    on Linux. That second one is None for the trash in the home folder,
    which takes only what is on the same drive. Other drives have their
    own at the top; where that cannot be written to, the next folder down
    towards the file that can be is used. None: there is nowhere."""
    folder = os.path.realpath(os.path.dirname(path))
    volume = _volume(folder)
    data = os.environ.get("XDG_DATA_HOME", "")
    home = os.path.realpath(os.path.join(
        data if os.path.isabs(data) else os.path.expanduser("~/.local/share"), "Trash"))
    if os.path.isabs(home) and _volume(_existing(home)) == volume and _usable(home):
        return home, None
    tops = [folder]
    while tops[0] != "/" and _volume(os.path.dirname(tops[0])) == volume:
        tops.insert(0, os.path.dirname(tops[0]))
    shared = os.path.join(tops[0], ".Trash")  # set up by an administrator
    if os.path.isdir(shared) and not os.path.islink(shared) and os.stat(shared).st_mode & stat.S_ISVTX:
        own = os.path.join(shared, str(os.getuid()))
        if _usable(own):
            return own, tops[0]
    for top in tops:
        own = os.path.join(top, f".Trash-{os.getuid()}")
        if _usable(own):
            return own, top
    return None


def trash_problem(path: str) -> str | None:
    """Why the file cannot be moved to the trash on Linux, or None."""
    try:
        if not os.access(os.path.dirname(path), os.W_OK | os.X_OK):
            return "the WebUI may not change the folder it is in"
        if _find_trash(path) is None:
            return "there is no place for a trash folder on its drive that the WebUI may write to"
    except Exception:
        return "the trash could not be checked"
    return None


def send_to_trash(paths: list[str]) -> None:
    """Linux only. Raises OSError when a path was not moved."""
    for path in paths:
        place = _find_trash(path)
        if place is None:
            raise OSError("no trash folder")
        trash, top = place
        files, info = os.path.join(trash, "files"), os.path.join(trash, "info")
        for folder in (trash, files, info):
            os.makedirs(folder, mode=0o700, exist_ok=True)
        # The folder without links, but a file that is a link stays one:
        # the link is moved, not what it points to.
        source = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
        origin = os.path.relpath(source, top) if top else source
        stem, extension = os.path.splitext(os.path.basename(path))
        while len(os.fsencode(stem + extension)) > 230:  # room for ".2" and ".trashinfo" in 255 bytes
            stem = stem[:-1]
        # Creating the info file reserves the name, against other programs
        # as well.
        for number in itertools.count(1):
            name = stem + (f".{number}" if number > 1 else "") + extension
            target, note = os.path.join(files, name), os.path.join(info, name + ".trashinfo")
            if os.path.lexists(target):
                continue
            try:
                handle = os.open(note, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                break
            except FileExistsError:
                continue
        try:
            with os.fdopen(handle, "w", encoding="ascii") as file:
                file.write(f"[Trash Info]\nPath={urllib.parse.quote(os.fsencode(origin))}\n"
                           f"DeletionDate={datetime.datetime.now():%Y-%m-%dT%H:%M:%S}\n")
            os.rename(source, target)
        except BaseException:
            os.unlink(note)
            raise


def problem(path: str, size: int) -> str | None:
    if sys.platform == "win32":
        return recycle_problem(path, size)
    if sys.platform == "linux":
        return trash_problem(path)
    return "deleting is only supported on Windows and Linux"


def send(paths: list[str]) -> None:
    if sys.platform == "win32":
        send_to_recycle_bin(paths)
    elif sys.platform == "linux":
        send_to_trash(paths)
    else:
        raise OSError("not supported")


def trash_folder(path: str) -> str | None:
    """Where the file would go, for the user: on a server without a
    desktop there is no other way to find, restore or empty it. None on
    Windows, where the Recycle Bin is not a folder to look into."""
    place = _find_trash(path) if sys.platform == "linux" else None
    return place[0] if place else None


class Deleter:
    """What the endpoints use. Everything about the host is passed in:

    ``allowed()`` whether deleting is switched on, ``roots()`` the model
    folders, ``in_use(path)`` a reason not to delete this model now, or
    None, and ``after(path)`` to let the host know. ``denied()`` is a
    reason why nothing may be deleted although it is switched on, or None.
    ``limited`` says that the bin has a size, so that several models have
    to fit in together.
    """

    def __init__(self, allowed: Callable, roots: Callable, in_use: Callable, after: Callable,
                 denied: Callable = lambda: None, send: Callable = send, problem: Callable = problem,
                 where: Callable = trash_folder, limited: bool = sys.platform == "win32") -> None:
        self._switched_on, self._roots, self._in_use, self._after = allowed, roots, in_use, after
        self._denied, self._send, self._problem, self._where, self._limited = denied, send, problem, where, limited

    def refusal(self) -> str | None:
        """Why nothing at all can be deleted, or None."""
        return self._denied() if self._switched_on() else "deleting is switched off in the settings"

    def _root_of(self, path: str) -> str | None:
        """The model folder ``path`` lies in (never ``path`` itself)."""
        real = os.path.normcase(os.path.abspath(path))
        for root in self._roots():
            start = os.path.normcase(os.path.abspath(root)) + os.sep
            if real.startswith(start) and not any(map(is_trash, real[len(start):].split(os.sep))):
                return os.path.abspath(root)
        return None

    def _remove_if_empty(self, folder: str) -> bool:
        try:
            if self._root_of(folder) is None or os.path.islink(folder) or os.path.isjunction(folder):
                return False
            entries = os.listdir(folder)
            if not entries:
                os.rmdir(folder)
            elif all(e.lower() in _EXPLORER_FILES and os.path.isfile(os.path.join(folder, e)) for e in entries):
                self._send([folder])
            else:
                return False
            return not os.path.exists(folder)
        except Exception:
            return False  # in use, or no permission: it just stays

    def _inspect(self, path: str, check_bin: bool = True) -> tuple[list[str], int, str | None]:
        path = os.path.abspath(path)
        if self._root_of(path) is None or not path.lower().endswith(MODEL_EXTENSIONS):
            return [], 0, "it is not in a model folder"
        if not os.path.isfile(path):
            return [], 0, "the file no longer exists"
        files = files_of(path)
        size = sum(os.path.getsize(f) for f in files)
        return files, size, self._in_use(path) or (self._problem(path, size) if check_bin else None)

    def plan(self, path: str) -> dict | None:
        """What deleting would do, for the popup; None when switched off."""
        if not self._switched_on():
            return None
        files, size, blocked = self._inspect(path)
        blocked = self._denied() or blocked
        return {"files": [os.path.basename(f) for f in files], "size": size, "blocked": blocked,
                "bin": BIN_NAME, "folders": [] if blocked else self._places([path])}

    def _places(self, paths: list[str]) -> list[str]:
        one_each = {os.path.dirname(p): p for p in paths}.values()
        return sorted({place for place in map(self._where, one_each) if place})

    def plan_many(self, paths: list[str]) -> dict | None:
        """plan() for several models at once: ``items`` that can go,
        ``skipped`` ones with the reason, and ``blocked`` when the Recycle
        Bin cannot take all of them together."""
        if self.refusal():
            return None
        items, skipped, sizes = [], [], {}
        for path in paths:
            files, size, reason = self._inspect(path, check_bin=not self._limited)
            if reason:
                skipped.append({"name": os.path.basename(path), "reason": reason})
                continue
            items.append({"path": path, "files": [os.path.basename(f) for f in files]})
            # A folder can be a link to another drive.
            drive = os.path.splitdrive(os.path.realpath(os.path.dirname(path)))[0].lower()
            first, total = sizes.get(drive, (path, 0))
            sizes[drive] = (first, total + size)
        problems = [self._problem(first, total) for first, total in sizes.values()] if self._limited else []
        blocked = next((p.replace("it is too large", "they are too large together") for p in problems if p), None)
        return {"items": items, "skipped": skipped, "blocked": blocked,
                "size": sum(total for _, total in sizes.values()),
                "bin": BIN_NAME, "folders": self._places([i["path"] for i in items])}

    def finish(self, path: str) -> int:
        """After several deletes: remove every empty folder below the model
        folder ``path`` was in, and let the host know. Returns how many
        folders were removed."""
        if self.refusal():
            return 0
        count = 0
        root = self._root_of(path)
        if root is not None:
            for folder, _, _ in os.walk(root, topdown=False):
                count += self._remove_if_empty(folder)
        self._tell_host(path)
        return count

    def _tell_host(self, path: str) -> None:
        try:
            self._after(path)
        except Exception:
            pass  # the host's lists catch up at its next refresh

    def delete(self, path: str, confirmed, more_follow: bool = False) -> Deleted:
        """Delete exactly what was confirmed; raises Refused when nothing
        was deleted. With ``more_follow`` the clean-up is left to
        finish()."""
        refusal = self.refusal()
        if refusal:
            raise Refused(refusal)
        files, _, blocked = self._inspect(path)
        if blocked:
            raise Refused(blocked)
        if not isinstance(confirmed, list) or confirmed != [os.path.basename(f) for f in files]:
            raise Refused("the files have changed since you were asked; try again")
        try:
            self._send(files[:1])
        except Exception as error:
            if os.path.lexists(files[0]):
                reason = "it is probably in use" if sys.platform == "win32" else getattr(error, "strerror", None) or error
                raise Refused(f"it could not be moved; {reason}") from None
        logger.info("model-filter: moved to the %s: %s", BIN_NAME, files[0])
        left = []
        for side_file in files[1:]:
            try:
                self._send([side_file])
            except Exception:
                if os.path.lexists(side_file):
                    left.append(os.path.basename(side_file))
        if more_follow:
            return Deleted(left, 0)
        folders, folder = 0, os.path.dirname(files[0])
        while self._remove_if_empty(folder):
            folders, folder = folders + 1, os.path.dirname(folder)
        self._tell_host(files[0])
        return Deleted(left, folders)
