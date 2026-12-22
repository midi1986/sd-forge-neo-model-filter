import json
import os
import shutil
import tempfile
import unittest

from lib_model_filter import usermeta

VALID = ["sd", "xl", "flux", "klein", "anima"]


class PlanUpdate(unittest.TestCase):
    def test_sets_a_missing_preset(self):
        self.assertEqual(
            usermeta.plan_update({"notes": "keep me"}, "sd version", "xl", VALID),
            ("updated", {"notes": "keep me", "sd version": "xl"}),
        )

    def test_replaces_unknown(self):
        status, new = usermeta.plan_update({"sd version": "Unknown"}, "sd version", "flux", VALID)
        self.assertEqual((status, new["sd version"]), ("updated", "flux"))

    def test_replaces_a_legacy_name_the_host_no_longer_accepts(self):
        # Older host versions stored "SDXL" / "Flux"; today's host only
        # accepts preset names and reads anything else as Unknown.
        status, new = usermeta.plan_update({"sd version": "SDXL"}, "sd version", "xl", VALID)
        self.assertEqual((status, new["sd version"]), ("updated", "xl"))

    def test_keeps_a_valid_preset_that_agrees(self):
        self.assertEqual(usermeta.plan_update({"sd version": "xl"}, "sd version", "xl", VALID), ("already_set", None))

    def test_never_overwrites_a_valid_preset_that_disagrees(self):
        self.assertEqual(usermeta.plan_update({"sd version": "klein"}, "sd version", "flux", VALID), ("conflict", None))

    def test_undetected_or_unsupported_architecture_changes_nothing(self):
        for arch in ("unknown", "", None, "not-a-preset"):
            self.assertEqual(usermeta.plan_update({}, "sd version", arch, VALID), ("undetected", None), arch)

    def test_does_not_mutate_its_input(self):
        original = {"sd version": "Unknown"}
        usermeta.plan_update(original, "sd version", "xl", VALID)
        self.assertEqual(original, {"sd version": "Unknown"})

    def test_the_key_is_the_one_asked_for(self):
        status, new = usermeta.plan_update({"sd version": "xl"}, "sd_arch", "xl", VALID)
        self.assertEqual((status, new), ("updated", {"sd version": "xl", "sd_arch": "xl"}))


class WritePresets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def model(self, name, sidecar=None, raw=None):
        path = os.path.join(self.tmp, name + ".safetensors")
        open(path, "wb").close()
        if sidecar is not None or raw is not None:
            with open(os.path.join(self.tmp, name + ".json"), "w", encoding="utf8") as f:
                f.write(raw if raw is not None else json.dumps(sidecar))
        return path

    def sidecar(self, name):
        with open(os.path.join(self.tmp, name + ".json"), encoding="utf8") as f:
            return json.load(f)

    def test_updates_and_preserves_other_fields(self):
        a = self.model("a", {"description": "d", "sd version": "SDXL", "activation text": "trés", "preferred weight": 0.8})
        summary = usermeta.write_presets([(a, "sd version")], lambda p: "xl", VALID)
        self.assertEqual(self.sidecar("a"), {"description": "d", "sd version": "xl", "activation text": "trés", "preferred weight": 0.8})
        self.assertEqual(summary["updated"], 1)

    def test_creates_a_sidecar_when_there_is_none(self):
        a = self.model("a")
        usermeta.write_presets([(a, "sd_arch")], lambda p: "flux", VALID)
        self.assertEqual(self.sidecar("a"), {"sd_arch": "flux"})

    def test_arch_is_looked_up_by_the_model_path(self):
        a, b = self.model("a"), self.model("b")
        archs = {a: "xl", b: "anima"}
        usermeta.write_presets([(a, "sd version"), (b, "sd version")], archs.get, VALID)
        self.assertEqual((self.sidecar("a")["sd version"], self.sidecar("b")["sd version"]), ("xl", "anima"))

    def test_unreadable_sidecar_is_left_exactly_as_it_is(self):
        a = self.model("a", raw="{ this is not json")
        summary = usermeta.write_presets([(a, "sd version")], lambda p: "xl", VALID)
        with open(os.path.join(self.tmp, "a.json"), encoding="utf8") as f:
            self.assertEqual(f.read(), "{ this is not json")
        self.assertEqual((summary["errors"], summary["updated"]), (1, 0))

    def test_sidecar_that_is_not_an_object_is_left_alone(self):
        a = self.model("a", raw="[1, 2]")
        summary = usermeta.write_presets([(a, "sd version")], lambda p: "xl", VALID)
        self.assertEqual(self.sidecar("a"), [1, 2])
        self.assertEqual(summary["errors"], 1)

    def test_files_that_need_no_change_are_not_rewritten(self):
        a = self.model("a", {"sd version": "xl"})
        sidecar_path = os.path.join(self.tmp, "a.json")
        os.utime(sidecar_path, (1_000_000_000, 1_000_000_000))
        usermeta.write_presets([(a, "sd version")], lambda p: "xl", VALID)
        self.assertEqual(int(os.stat(sidecar_path).st_mtime), 1_000_000_000)

    def test_summary_counts_every_outcome(self):
        files = [
            (self.model("new"), "sd version"),
            (self.model("legacy", {"sd version": "Flux"}), "sd version"),
            (self.model("same", {"sd version": "xl"}), "sd version"),
            (self.model("differs", {"sd version": "klein"}), "sd version"),
            (self.model("mystery"), "sd version"),
            (self.model("broken", raw="nope"), "sd version"),
        ]
        archs = {files[0][0]: "xl", files[1][0]: "flux", files[2][0]: "xl", files[3][0]: "flux",
                 files[4][0]: "unknown", files[5][0]: "xl"}
        summary = usermeta.write_presets(files, archs.get, VALID)
        self.assertEqual(summary, {"updated": 2, "already_set": 1, "conflict": 1, "undetected": 1, "errors": 1})
        self.assertEqual(self.sidecar("differs"), {"sd version": "klein"})
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "mystery.json")))

    def test_a_failing_arch_lookup_counts_as_an_error_and_continues(self):
        a, b = self.model("a"), self.model("b")

        def arch_for(path):
            if path == a:
                raise RuntimeError("state not ready")
            return "xl"

        summary = usermeta.write_presets([(a, "sd version"), (b, "sd version")], arch_for, VALID)
        self.assertEqual((summary["errors"], summary["updated"]), (1, 1))

    def test_no_temp_files_are_left_behind(self):
        a = self.model("a")
        usermeta.write_presets([(a, "sd version")], lambda p: "xl", VALID)
        self.assertEqual(sorted(os.listdir(self.tmp)), ["a.json", "a.safetensors"])

    def test_describe_summary(self):
        text = usermeta.describe({"updated": 2, "already_set": 1, "conflict": 1, "undetected": 3, "errors": 0})
        self.assertEqual(text, "Presets written: 2 set, 1 already set, 1 kept (differs from detection), 3 not detected")
        self.assertEqual(
            usermeta.describe({"updated": 0, "already_set": 5, "conflict": 0, "undetected": 0, "errors": 2}),
            "Presets written: 0 set, 5 already set, 2 failed",
        )


if __name__ == "__main__":
    unittest.main()
