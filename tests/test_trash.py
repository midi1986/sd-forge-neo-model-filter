"""Deleting a model (lib_model_filter/trash.py and its endpoint). Only
temporary files; nothing here touches the real Recycle Bin."""

import os
import sys
import tempfile
import unittest
from unittest import mock

from lib_model_filter import state, trash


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
        path = self.make("m.safetensors", "M.json", "m.png", "m.preview.webp", "m.civitai.info", "m.txt")
        names = self.names(path)
        self.assertEqual(names[0], "m.safetensors")
        self.assertEqual(sorted(names[1:]), ["M.json", "m.civitai.info", "m.png", "m.preview.webp", "m.txt"])

    def test_everything_else_stays(self):
        path = self.make("m.safetensors", "m2.png", "m.old.json", "m.zip", "notes.txt", "m", "xm.png")
        os.mkdir(os.path.join(self.root, "m.json"))
        self.assertEqual(self.names(path), ["m.safetensors"])

    def test_side_files_shared_with_another_format_stay(self):
        path = self.make("m.safetensors", "M.ckpt", "m.json")
        self.assertEqual(self.names(path), ["m.safetensors"])

    def test_side_files_of_a_longer_named_model_stay(self):
        path = self.make("m.safetensors", "m.preview.safetensors", "m.preview.png", "m.png")
        self.assertEqual(self.names(path), ["m.safetensors", "m.png"])


class DeleterCase(Case):
    def setUp(self):
        super().setUp()
        self.allowed, self.in_use, self.problem, self.locked = True, None, None, set()
        self.sent, self.after = [], []
        self.deleter = trash.Deleter(
            lambda: self.allowed, lambda: [self.root], lambda path: self.in_use, self.after.append,
            send=self.send, problem=lambda path, size: self.problem)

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
        self.assertEqual(plan, {"files": ["m.safetensors", "m.json"], "size": 10, "blocked": None})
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
        self.refused(path, ["m.safetensors", "m.json"], "in use")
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
        with mock.patch.object(sys, "platform", "linux"):
            self.assertIn("only supported on Windows", trash.recycle_problem("/x/m.safetensors", 1))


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
