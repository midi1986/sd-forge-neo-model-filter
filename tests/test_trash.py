"""Deleting a model (lib_model_filter/trash.py and its endpoint). Only
temporary files; nothing here touches the real Recycle Bin or trash."""

import os
import sys
import tempfile
import unittest
import urllib.parse
from unittest import mock

from lib_model_filter import scan, state, trash

WINDOWS = sys.platform == "win32"
LINUX = sys.platform == "linux"


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = folder.name
        self.root = os.path.join(folder.name, "Lora")
        os.mkdir(self.root)

    def make(self, *names, folder=None):
        for name in names:
            with open(os.path.join(folder or self.root, name), "wb") as f:
                f.write(b"12345")
        return os.path.join(folder or self.root, names[0])


class FilesOf(Case):
    def names(self, path):
        return [os.path.basename(f) for f in trash.files_of(path)]

    def test_model_first_then_its_side_files(self):
        path = self.make("m.safetensors", "M.json" if WINDOWS else "m.json", "m.png", "m.preview.webp", "m.civitai.info", "m.txt")
        names = self.names(path)
        self.assertEqual(names[0], "m.safetensors")
        self.assertEqual(sorted(n.lower() for n in names[1:]), ["m.civitai.info", "m.json", "m.png", "m.preview.webp", "m.txt"])

    def test_everything_else_stays(self):
        path = self.make("m.safetensors", "m2.png", "m.old.json", "m.zip", "notes.txt", "m", "xm.png")
        os.mkdir(os.path.join(self.root, "m.json"))
        self.assertEqual(self.names(path), ["m.safetensors"])

    def test_side_files_shared_with_another_format_stay(self):
        path = self.make("m.safetensors", "M.ckpt" if WINDOWS else "m.ckpt", "m.json")
        self.assertEqual(self.names(path), ["m.safetensors"])

    @unittest.skipUnless(LINUX, "file names that differ only in case")
    def test_names_that_differ_only_in_case(self):
        lower = self.make("m.safetensors", "m.png", "M.json")
        upper = self.make("M.safetensors", "M.png")
        self.assertEqual(self.names(lower), ["m.safetensors", "m.png"])
        self.assertEqual(self.names(upper), ["M.safetensors", "M.json", "M.png"])

    def test_side_files_of_a_longer_named_model_stay(self):
        path = self.make("m.safetensors", "m.preview.safetensors", "m.preview.png", "m.png")
        self.assertEqual(self.names(path), ["m.safetensors", "m.png"])


class DeleterCase(Case):
    def setUp(self):
        super().setUp()
        self.allowed, self.in_use, self.problem, self.locked = True, None, None, set()
        self.sent, self.after, self.denied, self.folder = [], [], None, None
        self.deleter = trash.Deleter(
            lambda: self.allowed, lambda: [self.root], lambda path: self.in_use, self.after.append,
            lambda: self.denied, send=self.send, problem=lambda path, size: self.problem,
            where=lambda path: self.folder, limited=True)

    def send(self, paths):
        for path in paths:
            if os.path.basename(path) in self.locked:
                raise OSError("locked")
            self.sent.append(os.path.basename(path))
            os.remove(path)

    def refused(self, path, files, text):
        with self.assertRaises(trash.Refused) as caught:
            self.deleter.delete(path, files)
        self.assertIn(text, str(caught.exception))
        self.assertEqual((self.sent, self.after), ([], []))


class Deleting(DeleterCase):
    def test_plan_changes_nothing_and_delete_does_what_it_said(self):
        path = self.make("m.safetensors", "m.json", "other.safetensors")
        plan = self.deleter.plan(path)
        self.assertEqual(plan, {"files": ["m.safetensors", "m.json"], "size": 10, "blocked": None, "bin": trash.BIN_NAME, "folders": []})
        self.assertEqual(self.sent, [])
        self.assertEqual(self.deleter.delete(path, plan["files"]), ([], 0))
        self.assertEqual(self.sent, ["m.safetensors", "m.json"])
        self.assertEqual(os.listdir(self.root), ["other.safetensors"])
        self.assertEqual(self.after, [path])

    def test_switched_off(self):
        path = self.make("m.safetensors")
        self.allowed = False
        self.assertIsNone(self.deleter.plan(path))
        self.refused(path, ["m.safetensors"], "switched off")

    def test_denied_says_why_and_does_nothing(self):
        path = self.make("m.safetensors")
        self.folder, self.denied = "/x/.Trash-1", "it has no login"
        plan = self.deleter.plan(path)
        self.assertEqual((plan["blocked"], plan["folders"]), (self.denied, []))
        self.assertIsNone(self.deleter.plan_many([path]))
        self.assertEqual(self.deleter.finish(path), 0)
        self.refused(path, ["m.safetensors"], "no login")
        self.denied = None
        self.assertEqual(self.deleter.plan(path)["folders"], ["/x/.Trash-1"])
        self.assertEqual(self.deleter.plan_many([path])["folders"], ["/x/.Trash-1"])

    def test_what_is_in_a_trash_folder_is_not_a_model(self):
        for name in (".Trash-1000", ".Trash"):
            folder = os.path.join(self.root, name, "files")
            os.makedirs(folder)
            path = self.make("m.safetensors", folder=folder)
            self.refused(path, ["m.safetensors"], "not in a model folder")
            os.remove(path)
        kept = self.make("n.safetensors")
        self.make("t.safetensors", folder=os.path.join(self.root, ".Trash-1000"))
        self.assertEqual(scan.iter_model_files([self.root]), [kept])
        self.assertEqual(self.deleter.finish(kept), 0)
        self.assertTrue(os.path.isdir(os.path.join(self.root, ".Trash-1000", "files")))

    def test_in_use_or_no_recycle_bin(self):
        path = self.make("m.safetensors")
        self.in_use = "it is the selected checkpoint"
        self.assertEqual(self.deleter.plan(path)["blocked"], self.in_use)
        self.refused(path, ["m.safetensors"], "selected checkpoint")
        self.in_use, self.problem = None, "it is too large"
        self.assertEqual(self.deleter.plan(path)["blocked"], self.problem)
        self.refused(path, ["m.safetensors"], "too large")

    def test_only_what_was_confirmed(self):
        path = self.make("m.safetensors", "m.json")
        for files in (["m.safetensors"], None, [], "m.safetensors", ["m.safetensors", "m.json", "x"]):
            self.refused(path, files, "have changed")

    def test_only_models_in_the_model_folders(self):
        self.refused(self.make("m.safetensors", folder=self.base), ["m.safetensors"], "not in a model folder")
        os.mkdir(self.root + "2")
        self.refused(self.make("m.safetensors", folder=self.root + "2"), ["m.safetensors"], "not in a model folder")
        self.refused(self.make("notes.txt"), ["notes.txt"], "not in a model folder")
        up = os.path.join(self.root, "..", "m.safetensors")
        self.refused(up, ["m.safetensors"], "not in a model folder")

    def test_missing_file(self):
        self.refused(os.path.join(self.root, "gone.safetensors"), ["gone.safetensors"], "no longer exists")

    def test_a_locked_model_keeps_its_side_files(self):
        path = self.make("m.safetensors", "m.json")
        self.locked = {"m.safetensors"}
        self.refused(path, ["m.safetensors", "m.json"], "in use" if WINDOWS else "locked")
        self.assertEqual(sorted(os.listdir(self.root)), ["m.json", "m.safetensors"])

    def test_a_locked_side_file_is_reported(self):
        path = self.make("m.safetensors", "m.json", "m.png")
        self.locked = {"m.json"}
        self.assertEqual(self.deleter.delete(path, ["m.safetensors", "m.json", "m.png"]).left, ["m.json"])
        self.assertEqual(os.listdir(self.root), ["m.json"])

    def test_the_host_failing_to_refresh_is_not_a_failed_delete(self):
        path = self.make("m.safetensors")
        self.deleter._after = mock.Mock(side_effect=RuntimeError)
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"]).left, [])


@unittest.skipUnless(sys.platform == "win32", "Windows only")
class RecycleProblem(Case):
    """The registry and drive checks, with the answers replaced."""

    def ask(self, size=1000, drive=3, used=0, **values):
        import ctypes
        import winreg

        def query(handle, name):
            if name not in values:
                raise FileNotFoundError
            return values[name], 4

        real = ctypes.WinDLL("kernel32")
        kernel32 = mock.Mock(wraps=real)
        kernel32.GetDriveTypeW = lambda root: drive
        with mock.patch.object(winreg, "OpenKey", mock.MagicMock()), \
                mock.patch.object(winreg, "QueryValueEx", query), \
                mock.patch.object(trash, "_bin_usage", lambda root: used), \
                mock.patch.object(ctypes, "WinDLL", lambda *a, **k: kernel32):
            return trash.recycle_problem(self.make("m.safetensors"), size)

    def test_answers(self):
        self.assertIsNone(self.ask(MaxCapacity=1, NukeOnDelete=0))
        self.assertIsNone(self.ask())
        self.assertIn("too large", self.ask(size=1024 * 1024, MaxCapacity=1))
        self.assertIn("too large", self.ask(size=10 ** 18))
        self.assertIsNone(self.ask(used=1024 * 1024 - 1001, MaxCapacity=1))
        self.assertIn("too full", self.ask(used=1024 * 1024 - 1000, MaxCapacity=1))
        self.assertIn("too full", self.ask(used=10 ** 18))
        self.assertIn("switched off for its drive", self.ask(NukeOnDelete=1))
        self.assertIn("switched off on this computer", self.ask(NoRecycleFiles=1))
        self.assertIn("no Recycle Bin", self.ask(drive=4))
        self.assertIn("could not be checked", self.ask(MaxCapacity="junk"))

    def test_other_systems(self):
        with mock.patch.object(sys, "platform", "darwin"):
            self.assertIn("only supported on Windows and Linux", trash.problem("/x/m.safetensors", 1))
            self.assertRaises(OSError, trash.send, ["/x/m.safetensors"])


@unittest.skipUnless(LINUX, "Linux only")
class LinuxTrash(Case):
    """The real thing, with a trash folder of its own. Another drive is
    acted out: it begins at self.drive."""

    def setUp(self):
        super().setUp()
        self.base = os.path.realpath(self.base)
        self.root = os.path.join(self.base, "drive", "models", "Lora")
        os.makedirs(self.root)
        self.data = os.path.join(self.base, "data")
        environment = mock.patch.dict(os.environ, {"XDG_DATA_HOME": self.data})
        environment.start()
        self.addCleanup(environment.stop)
        self.drive = None
        real = trash._volume
        volume = mock.patch.object(trash, "_volume", lambda folder: (
            (1, "drive") if self.drive and (os.path.realpath(folder) + "/").startswith(self.drive + "/") else real(folder)))
        volume.start()
        self.addCleanup(volume.stop)
        self.own = f".Trash-{os.getuid()}"

    def entry(self, folder, name):
        with open(os.path.join(folder, "info", name + ".trashinfo"), encoding="ascii") as file:
            lines = file.read().split("\n")
        self.assertEqual((lines[0], lines[3:]), ("[Trash Info]", [""]))
        self.assertRegex(lines[2], r"^DeletionDate=\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")
        self.assertTrue(os.path.lexists(os.path.join(folder, "files", name)))
        return urllib.parse.unquote(lines[1].removeprefix("Path="))

    def test_the_home_trash(self):
        path = self.make("ä b%.safetensors")
        home = os.path.join(self.data, "Trash")
        self.assertIsNone(trash.problem(path, 1))
        self.assertEqual(trash.trash_folder(path), home)
        self.assertFalse(os.path.exists(self.data))  # asking changes nothing
        trash.send([path])
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self.entry(home, "ä b%.safetensors"), path)
        self.assertEqual(os.stat(home).st_mode & 0o777, 0o700)

    def test_nothing_in_the_trash_is_overwritten(self):
        home = os.path.join(self.data, "Trash")
        for text in ("one", "two", "three"):
            path = self.make("m.safetensors")
            with open(path, "w") as file:
                file.write(text)
            trash.send([path])
        os.remove(os.path.join(home, "info", "m.2.safetensors.trashinfo"))  # half an entry is still one
        trash.send([self.make("m.safetensors")])
        contents = {}
        for name in os.listdir(os.path.join(home, "files")):
            with open(os.path.join(home, "files", name)) as file:
                contents[name] = file.read()
        self.assertEqual(contents, {"m.safetensors": "one", "m.2.safetensors": "two", "m.3.safetensors": "three",
                                    "m.4.safetensors": "12345"})

    def test_a_name_another_program_has_reserved_is_left_alone(self):
        home = os.path.join(self.data, "Trash")
        os.makedirs(os.path.join(home, "info"))
        reserved = os.path.join(home, "info", "m.safetensors.trashinfo")
        with open(reserved, "w") as file:
            file.write("theirs")
        trash.send([self.make("m.safetensors")])
        with open(reserved) as file:
            self.assertEqual(file.read(), "theirs")
        self.assertEqual(os.listdir(os.path.join(home, "files")), ["m.2.safetensors"])

    def test_long_names(self):
        name = "ä" * 121 + ".safetensors"
        for _ in range(2):
            trash.send([self.make(name)])
        entries = os.listdir(os.path.join(self.data, "Trash", "files"))
        self.assertEqual(len(entries), 2)
        self.assertEqual(self.entry(os.path.join(self.data, "Trash"), entries[0]), os.path.join(self.root, name))

    def test_another_drive_has_its_own(self):
        self.drive = os.path.join(self.base, "drive")
        path = self.make("m.safetensors")
        trash.send([path])
        self.assertEqual(self.entry(os.path.join(self.drive, self.own), "m.safetensors"), "models/Lora/m.safetensors")
        self.assertFalse(os.path.exists(self.data))

    def test_the_administrators_trash_folder_only_if_it_is_safe(self):
        self.drive = os.path.join(self.base, "drive")
        shared = os.path.join(self.drive, ".Trash")
        path = self.make("m.safetensors")
        os.mkdir(shared)
        self.assertEqual(trash.trash_folder(path), os.path.join(self.drive, self.own))
        os.chmod(shared, 0o1777)
        self.assertEqual(trash.trash_folder(path), os.path.join(shared, str(os.getuid())))
        trash.send([path])
        self.assertEqual(self.entry(os.path.join(shared, str(os.getuid())), "m.safetensors"), "models/Lora/m.safetensors")
        os.rename(shared, shared + "2")
        os.symlink(shared + "2", shared)
        self.assertEqual(trash.trash_folder(self.make("m.safetensors")), os.path.join(self.drive, self.own))

    def test_where_the_webui_may_not_write(self):
        self.drive = os.path.join(self.base, "drive")
        path = self.make("m.safetensors")
        locked = {self.drive}
        real = os.access
        with mock.patch.object(os, "access", lambda folder, mode: folder not in locked and real(folder, mode)):
            self.assertEqual(trash.trash_folder(path), os.path.join(self.drive, "models", self.own))
            locked |= {os.path.join(self.drive, "models"), self.root}
            self.assertIn("may not change the folder", trash.problem(path, 1))
            self.assertIsNone(trash.trash_folder(path))
            self.assertRaises(OSError, trash.send, [path])
        self.assertTrue(os.path.exists(path))

    def test_a_link_as_trash_folder_is_not_used(self):
        self.drive = os.path.join(self.base, "drive")
        os.symlink(self.base, os.path.join(self.drive, self.own))
        path = self.make("m.safetensors")
        self.assertEqual(trash.trash_folder(path), os.path.join(self.drive, "models", self.own))

    def test_a_failed_move_leaves_nothing_behind(self):
        path = self.make("m.safetensors")
        with mock.patch.object(os, "rename", side_effect=OSError(18, "Invalid cross-device link")):
            self.assertRaises(OSError, trash.send, [path])
        self.assertTrue(os.path.exists(path))
        self.assertEqual(os.listdir(os.path.join(self.data, "Trash", "info")), [])

    def test_a_linked_model_moves_the_link_only(self):
        target = self.make("real.safetensors", folder=self.base)
        path = os.path.join(self.root, "m.safetensors")
        os.symlink(target, path)
        trash.send([path])
        self.assertFalse(os.path.lexists(path))
        self.assertTrue(os.path.exists(target))

    def test_deleter_with_the_real_defaults(self):
        folder = os.path.join(self.root, "sub")
        os.mkdir(folder)
        self.make("x.safetensors")
        path = self.make("m.safetensors", "m.png", folder=folder)
        deleter = trash.Deleter(lambda: True, lambda: [self.root], lambda p: None, lambda p: None)
        plan = deleter.plan_many([path])
        self.assertEqual((plan["blocked"], plan["skipped"], plan["bin"], plan["folders"]),
                         (None, [], "trash", [os.path.join(self.data, "Trash")]))
        self.assertEqual(deleter.delete(path, plan["items"][0]["files"]), ([], 1))
        self.assertEqual(os.listdir(self.root), ["x.safetensors"])
        with mock.patch.object(trash, "trash_problem", lambda p: "no place"):  # one model, not the whole plan
            plan = deleter.plan_many([os.path.join(self.root, "x.safetensors")])
        self.assertEqual((plan["blocked"], plan["skipped"][0]["reason"]), (None, "no place"))


class Folders(DeleterCase):
    def sub(self, *parts):
        folder = os.path.join(self.root, *parts)
        os.makedirs(folder, exist_ok=True)
        return folder

    def send(self, paths):
        if os.path.isdir(paths[0]):
            self.sent.append(os.path.basename(paths[0]))
            for name in os.listdir(paths[0]):
                os.remove(os.path.join(paths[0], name))
            os.rmdir(paths[0])
        else:
            super().send(paths)

    def test_folders_left_empty_go_too_but_never_the_model_folder(self):
        path = self.make("m.safetensors", folder=self.sub("a", "b"))
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"]), ([], 2))
        self.assertEqual(os.listdir(self.root), [])

    def test_a_folder_with_anything_in_it_stays(self):
        path = self.make("m.safetensors", "notes.txt", folder=self.sub("a"))
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"]).folders, 0)
        self.sub("b", "c")
        path = self.make("m.safetensors", folder=self.sub("b"))
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"]).folders, 0)
        self.assertEqual(sorted(os.listdir(self.root)), ["a", "b"])

    def test_a_folder_with_only_explorers_files_goes_to_the_bin(self):
        path = self.make("m.safetensors", "Desktop.ini", "Thumbs.db", folder=self.sub("a"))
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"]).folders, 1)
        self.assertEqual(self.sent, ["m.safetensors", "a"])

    def test_finish_sweeps_the_whole_model_folder_once(self):
        path = self.make("m.safetensors", folder=self.sub("a"))
        self.make("keep.safetensors", folder=self.sub("d"))
        self.sub("old", "older")
        outside = os.path.join(self.base, "outside")
        os.mkdir(outside)
        self.assertEqual(self.deleter.delete(path, ["m.safetensors"], more_follow=True), ([], 0))
        self.assertEqual((sorted(os.listdir(self.root)), self.after), (["a", "d", "old"], []))
        self.assertEqual(self.deleter.finish(path), 3)
        self.assertEqual((os.listdir(self.root), self.after), (["d"], [path]))
        self.assertTrue(os.path.isdir(outside) and os.path.isdir(self.root))

    def test_finish_does_nothing_when_switched_off(self):
        self.sub("old")
        self.allowed = False
        self.assertEqual(self.deleter.finish(os.path.join(self.root, "x.safetensors")), 0)
        self.assertEqual(os.listdir(self.root), ["old"])

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_a_link_to_a_folder_elsewhere_stays(self):
        import _winapi

        elsewhere = os.path.join(self.base, "elsewhere")
        os.mkdir(elsewhere)
        link = os.path.join(self.root, "link")
        _winapi.CreateJunction(elsewhere, link)
        self.deleter.finish(os.path.join(self.root, "x.safetensors"))
        self.assertTrue(os.path.isdir(link) and os.path.isdir(elsewhere))
        os.rmdir(link)


class Bulk(DeleterCase):
    def setUp(self):
        super().setUp()
        self.paths = [self.make(f"M{i}.safetensors", f"M{i}.json") for i in range(3)]
        self.state = state.FilterState()
        self.state.set_archs({p: "flux" for p in self.paths})
        self.state.set_deleter(self.deleter)
        self.routes = {}

        class App:
            def get(_, url):
                return lambda fn: self.routes.setdefault(url.rsplit("/", 1)[1], fn)
            post = get

        state.register_routes(App(), self.state)

    def plan(self, paths=None):
        return self.routes["delete-plan"]({"paths": [p.lower() for p in paths or self.paths]})

    def test_plan_then_batches_then_finish(self):
        plan = self.plan()
        self.assertEqual((plan["ok"], len(plan["items"]), plan["size"], plan["skipped"], plan["blocked"]), (True, 3, 30, [], None))
        self.assertEqual(self.sent, [])
        first = self.routes["delete-many"]({"items": plan["items"][:2]})
        self.assertEqual((first["deleted"], first["failed"]), (self.paths[:2], []))
        self.assertEqual((self.state.snapshot()["deleted"], list(self.state.archs)), (self.paths[:2], self.paths[2:]))
        self.assertEqual(self.after, [])
        self.assertEqual(self.routes["delete-finish"]({}), {"ok": True, "folders": 0})
        self.assertEqual(self.after, [self.paths[1]])
        self.assertEqual(sorted(os.listdir(self.root)), ["M2.json", "M2.safetensors"])

    def test_the_bin_must_take_all_of_them_together(self):
        self.deleter._problem = lambda path, size: "it is too large for the bin" if size > 25 else None
        self.assertIsNone(self.plan(self.paths[:2])["blocked"])
        self.assertEqual(self.plan()["blocked"], "they are too large together for the bin")

    def test_one_failure_does_not_stop_the_rest(self):
        items = self.plan()["items"]
        self.locked = {"M1.safetensors"}
        result = self.routes["delete-many"]({"items": items + [{"path": "/x.safetensors", "files": []}]})
        self.assertEqual(result["deleted"], [self.paths[0], self.paths[2]])
        self.assertEqual([f["name"] for f in result["failed"]], ["M1.safetensors", "x.safetensors"])

    def test_only_the_confirmed_files(self):
        items = self.plan()["items"]
        self.make("M0.png")
        result = self.routes["delete-many"]({"items": items[:1]})
        self.assertEqual((result["deleted"], self.sent), ([], []))
        self.assertIn("have changed", result["failed"][0]["reason"])

    def test_models_in_use_are_skipped_in_the_plan(self):
        self.in_use = "it is loaded"
        plan = self.plan()
        self.assertEqual((plan["items"], plan["skipped"][0]), ([], {"name": "M0.safetensors", "reason": "it is loaded"}))

    def test_switched_off_and_junk(self):
        items = self.plan()["items"]
        self.assertTrue(self.state.snapshot()["can_delete"])
        for junk in ({}, {"paths": 5, "items": 5}, {"paths": [None, 3], "items": [None, 3, {}]}):
            self.routes["delete-plan"](junk)
            self.routes["delete-many"](junk)
        self.assertEqual(self.routes["delete-finish"]({}), {"ok": True, "folders": 0})
        self.allowed = False
        self.assertFalse(self.state.snapshot()["can_delete"])
        self.assertFalse(self.plan()["ok"])
        self.assertFalse(self.routes["delete-many"]({"items": items})["ok"])
        self.state.set_deleter(None)
        self.assertFalse(self.state.snapshot()["can_delete"])
        self.assertFalse(self.plan()["ok"])
        self.assertEqual((self.sent, self.after), ([], []))


class Endpoint(DeleterCase):
    def setUp(self):
        super().setUp()
        self.state = state.FilterState()
        self.path = self.make("Model.safetensors", "Model.json")
        self.state.set_archs({self.path: "xl"})
        self.state.set_deleter(self.deleter)
        routes = {}

        class App:
            def get(self, url):
                return lambda fn: routes.setdefault(url.rsplit("/", 1)[1], fn)
            post = get

        state.register_routes(App(), self.state)
        self.info, self.delete = routes["info"], routes["delete"]

    def test_delete(self):
        files = self.info(path=self.path.lower())["delete"]["files"]
        self.assertEqual(self.state.snapshot()["deleted"], [])
        result = self.delete({"path": self.path.lower(), "files": files})
        self.assertEqual(result, {"ok": True, "left": []})
        self.assertEqual(self.state.snapshot()["deleted"], [self.path])
        self.assertNotIn(self.path, self.state.archs)
        self.assertIn("Model.safetensors", self.state.snapshot()["notice"])

    def test_a_restored_file_is_no_longer_reported(self):
        self.delete({"path": self.path, "files": ["Model.safetensors", "Model.json"]})
        self.make("Model.safetensors")
        self.assertEqual(self.state.snapshot()["deleted"], [])

    def test_refusals_change_nothing(self):
        for payload in (None, {}, {"path": self.path}, {"path": "/x.safetensors", "files": []}):
            result = self.delete(payload)
            self.assertFalse(result["ok"])
            self.assertTrue(result["error"])
        self.assertEqual((self.sent, self.state.snapshot()["deleted"]), ([], []))
        self.assertIn(self.path, self.state.archs)

    def test_off_or_not_wired_up(self):
        self.allowed = False
        self.assertIsNone(self.info(path=self.path)["delete"])
        self.assertFalse(self.delete({"path": self.path, "files": ["Model.safetensors", "Model.json"]})["ok"])
        self.state.set_deleter(None)
        self.assertIsNone(self.info(path=self.path)["delete"])
        self.assertFalse(self.delete({"path": self.path, "files": ["Model.safetensors", "Model.json"]})["ok"])
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
