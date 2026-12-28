import os
import sys
import tempfile
import unittest

from lib_model_filter import detect, state, subfamily


class TestFilterState(unittest.TestCase):
    def setUp(self):
        self.state = state.FilterState()

    def test_starts_empty(self):
        snap = self.state.snapshot()
        self.assertIsNone(snap["arch"])
        self.assertFalse(snap["scan_complete"])

    def test_current_arch_comes_from_the_injected_provider(self):
        # The current architecture is resolved by an injected callable
        # (scripts/model_filter.py owns the host-coupled resolution logic),
        # not a value set once and cached here -- state.py stays host-free.
        self.state.set_current_arch_provider(lambda: "xl")
        self.assertEqual(self.state.snapshot()["arch"], "xl")

    def test_current_arch_is_resolved_fresh_on_every_snapshot(self):
        # Must reflect a live checkpoint/preset change immediately -- with
        # no caching here -- since the client polls snapshot() repeatedly
        # and there is no "set" step to invalidate.
        calls = {"n": 0}

        def provider():
            calls["n"] += 1
            return "flux" if calls["n"] == 1 else "xl"

        self.state.set_current_arch_provider(provider)
        self.assertEqual(self.state.snapshot()["arch"], "flux")
        self.assertEqual(self.state.snapshot()["arch"], "xl")

    def test_current_arch_unknown_becomes_null(self):
        # If the provider ever reports the raw "unknown" sentinel, the
        # server must normalise it to None (JSON null) itself -- callers
        # (today's JS, and any future one) must never see the literal
        # string "unknown" and have to know to treat it specially.
        self.state.set_current_arch_provider(lambda: detect.UNKNOWN)
        self.assertIsNone(self.state.snapshot()["arch"])

    def test_current_arch_defaults_to_none_with_no_provider_installed(self):
        self.assertIsNone(self.state.snapshot()["arch"])

    def test_current_arch_provider_exception_degrades_to_none(self):
        def boom():
            raise RuntimeError("host not ready")

        self.state.set_current_arch_provider(boom)
        self.assertIsNone(self.state.snapshot()["arch"])

    def test_seed_archs_populates_arch_for_but_not_scan_complete(self):
        # The synchronous warm-start cache load must make arch_for() work
        # immediately, without prematurely claiming the (unvalidated) scan
        # is complete -- that flag is reserved for the real, revalidating
        # background scan via set_archs().
        self.state.seed_archs({"/models/a.safetensors": "flux"})
        self.assertEqual(self.state.arch_for("/models/a.safetensors"), "flux")
        self.assertFalse(self.state.snapshot()["scan_complete"])

    def test_mark_scan_started_resets_scan_complete_without_clearing_archs(self):
        self.state.set_archs({"/models/a.safetensors": "flux"})
        self.assertTrue(self.state.snapshot()["scan_complete"])

        self.state.mark_scan_started()

        self.assertFalse(self.state.snapshot()["scan_complete"])
        self.assertEqual(self.state.arch_for("/models/a.safetensors"), "flux")

    def test_set_archs_marks_scan_complete(self):
        self.state.set_archs({"/models/a.safetensors": "xl"})
        self.assertTrue(self.state.snapshot()["scan_complete"])

    def test_arch_for_known_path(self):
        self.state.set_archs({"/models/a.safetensors": "flux"})
        self.assertEqual(self.state.arch_for("/models/a.safetensors"), "flux")

    def test_arch_for_unknown_path_is_unknown(self):
        self.assertEqual(self.state.arch_for("/models/ghost.safetensors"), detect.UNKNOWN)

    def test_arch_for_is_path_normalised(self):
        self.state.set_archs({"/models/a.safetensors": "flux"})
        self.assertEqual(self.state.arch_for("/models/./a.safetensors"), "flux")

    @unittest.skipUnless(sys.platform == "linux", "file names that differ only in case")
    def test_models_that_differ_only_in_case_are_not_mixed_up(self):
        with tempfile.TemporaryDirectory() as folder:
            upper, lower = os.path.join(folder, "Foo.safetensors"), os.path.join(folder, "foo.safetensors")
            open(upper, "w").close()
            self.state.set_archs({upper: "xl", lower: "flux"})
            # Only one exists: the other is an old entry.
            self.assertEqual(self.state.find_path(lower), upper)
            open(lower, "w").close()
            self.assertIsNone(self.state.find_path(lower))
            self.assertEqual(self.state.find_paths([upper, lower]), {})

    def test_switches_are_read_checked_and_written(self):
        self.assertIsNone(self.state.snapshot()["options"])
        self.assertFalse(self.state.set_option("dim", True))
        stored = {"dim": True, "last": False, "hide": False, "mode": "nonsense"}

        def write(name, value):
            stored[name] = value
            return True

        routes = {}

        class App:
            def get(self, url):
                return lambda fn: routes.setdefault(url.rsplit("/", 1)[1], fn)
            post = get

        self.state.set_options(lambda: stored, write)
        state.register_routes(App(), self.state)
        self.assertEqual(self.state.snapshot()["options"], {"dim": True, "last": False, "hide": False, "mode": "Mixed"})
        self.assertEqual(routes["options"]({"name": "hide", "value": True}), {"ok": True})
        self.assertEqual(routes["options"]({"name": "mode", "value": "Family"}), {"ok": True})
        before = dict(stored)
        for bad in ({}, None, {"name": "hide", "value": 1}, {"name": "hide", "value": "true"}, {"name": "mode", "value": "x"},
                    {"name": "mode", "value": ["Mixed"]}, {"name": "sd_model_checkpoint", "value": True}, {"name": ["dim"], "value": True}):
            self.assertEqual(routes["options"](bad), {"ok": False}, bad)
        self.assertEqual(stored, before)
        self.state.set_options(lambda: {}, write)
        self.assertIsNone(self.state.snapshot()["options"])

    def test_snapshot_shape_is_stable(self):
        self.assertEqual(
            sorted(self.state.snapshot()),
            ["arch", "can_delete", "civitai_complete", "civitai_done", "civitai_revision", "civitai_status",
             "civitai_total", "deleted", "manual", "matches", "mode", "notice", "options", "preset_arch", "scan_complete", "subarch"],
        )

    def test_preset_architecture_comes_from_its_provider(self):
        self.assertIsNone(self.state.snapshot()["preset_arch"])
        self.state.set_preset_arch_provider(lambda: "xl")
        self.assertEqual(self.state.snapshot()["preset_arch"], "xl")

    def test_preset_architecture_provider_failure_degrades_to_none(self):
        def boom():
            raise RuntimeError("host changed")

        self.state.set_preset_arch_provider(boom)
        self.assertIsNone(self.state.snapshot()["preset_arch"])

    def test_snapshot_defaults_without_any_civitai_wiring(self):
        snap = self.state.snapshot()
        self.assertIsNone(snap["subarch"])
        self.assertIsNone(snap["matches"])
        self.assertEqual(snap["mode"], "Mixed")
        self.assertTrue(snap["civitai_complete"])
        self.assertEqual((snap["civitai_done"], snap["civitai_total"]), (0, 0))

    def test_module_singleton_exists(self):
        self.assertIsInstance(state.STATE, state.FilterState)


A = "/models/Lora/a.safetensors"
B = "/models/Lora/b.safetensors"
C = "/models/Lora/c.safetensors"
CKPT = "/models/Stable-diffusion/ckpt.safetensors"


class TestSubFamilyState(unittest.TestCase):
    def setUp(self):
        self.state = state.FilterState()
        self.table = subfamily.parse_compat(subfamily.DEFAULT_COMPAT_TEXT)
        self.config = (True, "Mixed", self.table)
        self.state.set_filter_config_provider(lambda: self.config)
        self.state.set_archs({A: "xl", B: "flux", C: detect.UNKNOWN, CKPT: "xl"})
        self.state.seed_base_models({A: "Pony", B: "Pony", C: "Illustrious", CKPT: "Pony"})

    def test_subarch_for_and_arch_for_use_resolve(self):
        self.assertEqual(self.state.subarch_for(A), "pony")
        # Civitai contradicting the file's own architecture is dropped.
        self.assertEqual(self.state.subarch_for(B), "")
        self.assertEqual(self.state.arch_for(B), "flux")
        # ...and only fills the architecture in when the file's is unknown.
        self.assertEqual(self.state.arch_for(C), "xl")
        self.assertEqual(self.state.subarch_for(C), "illustrious")

    def test_paths_are_normalised(self):
        self.assertEqual(self.state.subarch_for("/models/Lora/./a.safetensors"), "pony")

    def test_path_without_base_model_has_no_subfamily(self):
        self.assertEqual(self.state.subarch_for("/models/Lora/other.safetensors"), "")

    def test_answers_already_stored_are_used_while_the_lookup_is_off(self):
        # The setting decides whether anything is *sent*. Using what is
        # already on disk sends nothing.
        self.state.set_current_path_provider(lambda: CKPT)
        self.config = (False, "Mixed", self.table)
        self.assertEqual((self.state.subarch_for(A), self.state.source_for(A)), ("pony", "civitai"))
        self.assertEqual(self.state.arch_for(C), "xl")
        snap = self.state.snapshot()
        self.assertEqual(snap["subarch"], "pony")
        self.assertEqual(sorted(snap["matches"]), ["pony", "sdxl"])
        self.assertEqual(snap["civitai_status"], "off")

    def test_no_config_provider_means_disabled(self):
        self.state.set_filter_config_provider(None)
        self.assertEqual(self.state.subarch_for(A), "")

    def test_snapshot_reports_matches_for_selected_checkpoint(self):
        self.state.set_current_path_provider(lambda: CKPT)
        snap = self.state.snapshot()
        self.assertEqual(snap["subarch"], "pony")
        self.assertEqual(sorted(snap["matches"]), ["pony", "sdxl"])
        self.assertEqual(snap["mode"], "Mixed")

    def test_strict_mode_matches_only_itself(self):
        self.state.set_current_path_provider(lambda: CKPT)
        self.config = (True, "Strict", self.table)
        self.assertEqual(self.state.snapshot()["matches"], ["pony"])

    def test_family_mode_reports_no_matches(self):
        self.state.set_current_path_provider(lambda: CKPT)
        self.config = (True, "Family", self.table)
        snap = self.state.snapshot()
        self.assertIsNone(snap["matches"])
        self.assertEqual(snap["mode"], "Family")

    def test_no_selected_checkpoint_reports_no_matches(self):
        self.state.set_current_path_provider(lambda: None)
        snap = self.state.snapshot()
        self.assertIsNone(snap["subarch"])
        self.assertIsNone(snap["matches"])

    def test_civitai_progress_lifecycle(self):
        self.assertTrue(self.state.snapshot()["civitai_complete"])
        self.state.mark_civitai_started(10)
        snap = self.state.snapshot()
        self.assertFalse(snap["civitai_complete"])
        self.assertEqual((snap["civitai_done"], snap["civitai_total"]), (0, 10))
        self.state.set_civitai_progress(4, 10)
        self.assertEqual(self.state.snapshot()["civitai_done"], 4)
        self.state.set_base_models({A: "Illustrious"}, completed=False)
        self.assertFalse(self.state.snapshot()["civitai_complete"])
        self.assertEqual(self.state.subarch_for(A), "illustrious")
        self.state.set_base_models({A: "NoobAI"}, completed=True)
        self.assertTrue(self.state.snapshot()["civitai_complete"])
        self.assertEqual(self.state.subarch_for(A), "noobai")

    def test_status_follows_the_job(self):
        """What the progress line in the browser shows."""
        self.assertEqual(self.state.snapshot()["civitai_status"], "idle")
        self.state.mark_civitai_started(10)
        self.assertEqual(self.state.snapshot()["civitai_status"], "running")
        # A partial publish (LoRAs done, checkpoints still going) is not an end.
        self.state.set_base_models({A: "Pony"}, completed=False)
        self.assertEqual(self.state.snapshot()["civitai_status"], "running")
        self.state.set_base_models({A: "Pony"}, completed=True)
        self.assertEqual(self.state.snapshot()["civitai_status"], "done")

    def test_status_after_an_early_stop(self):
        self.state.mark_civitai_started(10)
        self.state.set_civitai_progress(4, 10)
        self.state.mark_civitai_stopped()
        snap = self.state.snapshot()
        self.assertEqual(snap["civitai_status"], "stopped")
        self.assertEqual((snap["civitai_done"], snap["civitai_total"]), (4, 10))
        # A stopped job is not running any more, and is not "complete".
        self.state.mark_civitai_started(10)
        self.assertEqual(self.state.snapshot()["civitai_status"], "running")

    def test_status_is_off_while_the_lookup_is_disabled(self):
        self.state.mark_civitai_started(10)
        self.config = (False, "Mixed", self.table)
        self.assertEqual(self.state.snapshot()["civitai_status"], "off")

    def test_notice_is_reported_and_asks_for_a_card_rebuild(self):
        """Used after presets are written into the models' metadata files:
        the message is shown in the progress line, and the cards -- which
        the host built from the old metadata -- are rebuilt."""
        self.assertEqual(self.state.snapshot()["notice"], "")
        start = self.state.snapshot()["civitai_revision"]
        self.state.set_notice("Presets written: 3 set, 0 already set", refresh_cards=True)
        snap = self.state.snapshot()
        self.assertEqual(snap["notice"], "Presets written: 3 set, 0 already set")
        self.assertEqual(snap["civitai_revision"], start + 1)

    def test_notice_without_a_card_rebuild(self):
        start = self.state.snapshot()["civitai_revision"]
        self.state.set_notice("Presets written: 0 set, 9 already set", refresh_cards=False)
        self.assertEqual(self.state.snapshot()["civitai_revision"], start)

    def test_a_new_scan_clears_the_notice(self):
        self.state.set_notice("old news", refresh_cards=False)
        self.state.mark_scan_started()
        self.assertEqual(self.state.snapshot()["notice"], "")

    def test_revision_bumps_on_every_published_result(self):
        """The frontend rebuilds cards whenever this number changes, so a
        partial result (LoRAs done, checkpoints still hashing) and a job
        that stopped early both reach the cards, not only a clean finish."""
        start = self.state.snapshot()["civitai_revision"]
        self.state.set_base_models({A: "Pony"}, completed=False)
        self.assertEqual(self.state.snapshot()["civitai_revision"], start + 1)
        self.state.set_base_models({A: "Pony"}, completed=True)
        self.assertEqual(self.state.snapshot()["civitai_revision"], start + 2)

    def test_seeding_does_not_bump_the_revision(self):
        start = self.state.snapshot()["civitai_revision"]
        self.state.seed_base_models({A: "Pony"})
        self.assertEqual(self.state.snapshot()["civitai_revision"], start)

    def test_seed_base_models_does_not_touch_completion(self):
        self.state.mark_civitai_started(3)
        self.state.seed_base_models({A: "Pony"})
        self.assertFalse(self.state.snapshot()["civitai_complete"])

    def test_raising_providers_degrade(self):
        def boom():
            raise RuntimeError("host not ready")

        self.state.set_filter_config_provider(boom)
        self.state.set_current_path_provider(boom)
        snap = self.state.snapshot()
        self.assertIsNone(snap["matches"])
        self.assertIsNone(snap["subarch"])
        self.assertEqual(snap["mode"], "Mixed")
        self.assertEqual(self.state.subarch_for(A), "")
        self.assertEqual(self.state.arch_for(A), "xl")

    def test_malformed_config_degrades(self):
        self.state.set_current_path_provider(lambda: CKPT)
        self.config = "nonsense"
        snap = self.state.snapshot()
        self.assertIsNone(snap["matches"])
        self.assertEqual(self.state.subarch_for(A), "")


if __name__ == "__main__":
    unittest.main()
