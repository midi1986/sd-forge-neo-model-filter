"""Name-based guesses, manual overrides, and the two endpoints behind the
card popup."""

import json
import os
import shutil
import tempfile
import unittest

from lib_model_filter import detect, overrides, state, subfamily

A = "/models/Lora/a.safetensors"
B = "/models/Lora/b.safetensors"
C = "/models/Lora/c.safetensors"
CKPT = "/models/Stable-diffusion/ckpt.safetensors"


class Base(unittest.TestCase):
    def setUp(self):
        self.state = state.FilterState()
        self.table = subfamily.parse_compat(subfamily.DEFAULT_COMPAT_TEXT)
        self.config = (True, "Mixed", self.table, True)
        self.state.set_filter_config_provider(lambda: self.config)
        self.state.set_archs({A: "xl", B: "xl", C: "flux", CKPT: "xl"})


class Hints(Base):
    def test_hint_fills_in_when_civitai_has_nothing(self):
        self.state.seed_hints({A: ("pony", "metadata")})
        self.assertEqual(self.state.subarch_for(A), "pony")
        self.assertEqual(self.state.source_for(A), "metadata")

    def test_civitai_wins_over_a_hint(self):
        self.state.seed_hints({A: ("pony", "filename")})
        self.state.seed_base_models({A: "Illustrious"})
        self.assertEqual((self.state.subarch_for(A), self.state.source_for(A)), ("illustrious", "civitai"))

    def test_hints_work_with_the_civitai_lookup_off(self):
        self.config = (False, "Mixed", self.table, True)
        self.state.seed_hints({A: ("pony", "metadata")})
        self.state.seed_base_models({B: "Illustrious"})
        self.assertEqual((self.state.subarch_for(A), self.state.source_for(A)), ("pony", "metadata"))
        # Off stops requests; an answer already stored still counts.
        self.assertEqual((self.state.subarch_for(B), self.state.source_for(B)), ("illustrious", "civitai"))

    def test_hints_can_be_switched_off(self):
        self.config = (True, "Mixed", self.table, False)
        self.state.seed_hints({A: ("pony", "metadata")})
        self.assertEqual((self.state.subarch_for(A), self.state.source_for(A)), ("", ""))

    def test_three_value_config_still_works_and_allows_hints(self):
        self.config = (True, "Mixed", self.table)
        self.state.seed_hints({A: ("pony", "metadata")})
        self.assertEqual(self.state.subarch_for(A), "pony")

    def test_hint_is_ignored_outside_the_sdxl_family(self):
        self.state.seed_hints({C: ("pony", "filename")})
        self.assertEqual(self.state.subarch_for(C), "")

    def test_selected_checkpoint_can_get_its_subfamily_from_a_hint(self):
        self.config = (False, "Mixed", self.table, True)
        self.state.seed_hints({CKPT: ("pony", "filename")})
        self.state.set_current_path_provider(lambda: CKPT)
        snap = self.state.snapshot()
        self.assertEqual(snap["subarch"], "pony")
        self.assertEqual(sorted(snap["matches"]), ["pony", "sdxl"])

    def test_source_of_plain_results(self):
        self.state.seed_base_models({A: "Pony"})
        self.assertEqual(self.state.source_for(A), "civitai")
        self.assertEqual(self.state.source_for(B), "")


class Overrides(Base):
    def test_override_wins_over_everything(self):
        self.state.seed_base_models({A: "Pony"})
        self.state.seed_hints({A: ("pony", "metadata")})
        self.state.set_override(A, "xl", "illustrious")
        self.assertEqual(
            (self.state.arch_for(A), self.state.subarch_for(A), self.state.source_for(A)),
            ("xl", "illustrious", "manual"),
        )

    def test_override_can_correct_the_architecture(self):
        self.state.set_archs({A: "sd"})
        self.state.set_override(A, "xl", "illustrious")
        self.assertEqual((self.state.arch_for(A), self.state.subarch_for(A)), ("xl", "illustrious"))

    def test_override_applies_even_with_everything_else_off(self):
        self.config = (False, "Mixed", self.table, False)
        self.state.set_override(A, "xl", "pony")
        self.assertEqual(self.state.subarch_for(A), "pony")

    def test_clearing_returns_to_automatic(self):
        self.state.seed_base_models({A: "Pony"})
        self.state.set_override(A, "xl", "illustrious")
        self.state.clear_override(A)
        self.assertEqual((self.state.subarch_for(A), self.state.source_for(A)), ("pony", "civitai"))

    def test_invalid_choice_is_refused(self):
        self.assertFalse(self.state.set_override(A, "flux", "pony"))
        self.assertEqual(self.state.overrides_snapshot(), {})
        self.assertTrue(self.state.set_override(A, "xl", "pony"))

    def test_paths_are_normalised(self):
        self.state.set_override("/models/Lora/./a.safetensors", "xl", "pony")
        self.assertEqual(self.state.subarch_for(A), "pony")

    def test_set_overrides_replaces_and_validates(self):
        self.state.set_overrides({A: ("xl", "pony"), B: ("nope", "nope"), C: "garbage"})
        self.assertEqual(self.state.overrides_snapshot(), {os.path.abspath(A): ("xl", "pony")})


class Describe(Base):
    def test_describe_reports_every_layer(self):
        self.state.seed_base_models({A: "Illustrious"})
        self.state.seed_hints({A: ("pony", "filename")})
        self.assertEqual(self.state.describe(A), {
            "arch": "xl", "subarch": "illustrious", "source": "civitai",
            "structural_arch": "xl", "base_model": "Illustrious",
            "hint": ["pony", "filename"], "override": None,
        })

    def test_find_path_matches_what_the_card_carries(self):
        # The host puts the full path, lower-cased, on each card.
        self.state.set_archs({os.path.join(os.sep, "Models", "Lora", "MyLora.safetensors"): "xl"})
        found = self.state.find_path(os.path.join(os.sep, "models", "lora", "mylora.safetensors"))
        self.assertEqual(found, os.path.abspath(os.path.join(os.sep, "Models", "Lora", "MyLora.safetensors")))
        self.assertIsNone(self.state.find_path("/somewhere/else.safetensors"))
        self.assertIsNone(self.state.find_path(None))


class FakeApp:
    def __init__(self):
        self.routes = {}

    def get(self, path):
        return lambda fn: self.routes.setdefault(("GET", path), fn)

    def post(self, path):
        return lambda fn: self.routes.setdefault(("POST", path), fn)


class Routes(Base):
    def setUp(self):
        super().setUp()
        self.saved = []
        self.app = FakeApp()
        state.register_routes(self.app, self.state)
        self.state.set_details_provider(lambda path: {"model_name": "Thing"} if path == os.path.abspath(A) else None)
        self.state.set_override_saver(lambda mapping: self.saved.append(dict(mapping)))
        self.info = self.app.routes[("GET", "/sd-forge-model-filter/info")]
        self.override = self.app.routes[("POST", "/sd-forge-model-filter/override")]

    def test_state_route_still_exists(self):
        self.assertIn(("GET", "/sd-forge-model-filter/state"), self.app.routes)

    def test_info(self):
        self.state.seed_base_models({A: "Pony"})
        result = self.info(path=A.upper())
        self.assertTrue(result["found"])
        self.assertEqual((result["arch"], result["subarch"], result["source"]), ("xl", "pony", "civitai"))
        self.assertEqual(result["details"], {"model_name": "Thing"})
        self.assertEqual([tuple(c[:2]) for c in result["choices"]], subfamily.choices())
        self.assertIn(["krea", "", "Krea 2"], result["choices"])

    def test_an_architecture_without_sub_families(self):
        self.state.set_archs({A: "unknown"})
        result = self.override({"path": A, "arch": "krea", "sub": ""})
        self.assertEqual((result["ok"], result["arch"], result["subarch"], result["source"]), (True, "krea", "", "manual"))
        self.assertEqual(self.saved, [{os.path.abspath(A): ("krea", "")}])
        self.state.set_overrides(self.saved[0])
        self.assertEqual(self.state.arch_for(A), "krea")

    def test_changes_are_reported_until_a_restart(self):
        self.state.set_overrides({B: ("xl", "pony")})  # the saved ones are on the host's cards already
        self.assertEqual(self.state.snapshot()["manual"], {})
        self.override({"path": A, "arch": "krea", "sub": ""})
        self.assertEqual(self.state.snapshot()["manual"], {os.path.abspath(A): ["krea", "", "manual"]})
        self.override({"path": A, "arch": "", "sub": ""})
        self.assertEqual(self.state.snapshot()["manual"], {os.path.abspath(A): ["xl", "", ""]})
        self.state.clear_override(B)  # a saved one
        self.assertEqual(set(self.state.snapshot()["manual"]), {os.path.abspath(A), os.path.abspath(B)})

    def test_info_for_an_unknown_path(self):
        self.assertEqual(self.info(path="/nope.safetensors"), {"found": False})

    def test_info_survives_a_failing_details_provider(self):
        def boom(path):
            raise RuntimeError("cache busy")

        self.state.set_details_provider(boom)
        self.assertIsNone(self.info(path=A)["details"])

    def test_override_sets_saves_and_reports(self):
        result = self.override({"path": A, "arch": "xl", "sub": "noobai"})
        self.assertEqual((result["ok"], result["subarch"], result["source"]), (True, "noobai", "manual"))
        self.assertEqual(self.saved, [{os.path.abspath(A): ("xl", "noobai")}])

    def test_override_with_empty_arch_clears(self):
        self.override({"path": A, "arch": "xl", "sub": "noobai"})
        result = self.override({"path": A, "arch": "", "sub": ""})
        self.assertEqual((result["ok"], result["source"]), (True, ""))
        self.assertEqual(self.saved[-1], {})

    def test_override_refuses_unknown_paths_and_bad_choices(self):
        self.assertEqual(self.override({"path": "/etc/passwd", "arch": "xl", "sub": "pony"})["ok"], False)
        self.assertEqual(self.override({"path": A, "arch": "xl", "sub": "<script>"})["ok"], False)
        self.assertEqual(self.override("not a dict")["ok"], False)
        self.assertEqual(self.override({})["ok"], False)
        self.assertEqual(self.saved, [])

    def test_a_failing_saver_does_not_lose_the_override(self):
        def boom(mapping):
            raise OSError("disk full")

        self.state.set_override_saver(boom)
        result = self.override({"path": A, "arch": "xl", "sub": "pony"})
        self.assertTrue(result["ok"])
        self.assertEqual(self.state.subarch_for(A), "pony")


class Store(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.path = os.path.join(self.tmp, "cache", "overrides.json")

    def test_round_trip(self):
        overrides.save(self.path, {"/m/a.safetensors": ("xl", "pony")})
        self.assertEqual(overrides.load(self.path), {"/m/a.safetensors": ("xl", "pony")})

    def test_missing_or_corrupt_file_is_empty(self):
        self.assertEqual(overrides.load(self.path), {})
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            f.write("{{{")
        self.assertEqual(overrides.load(self.path), {})

    def test_malformed_entries_are_dropped(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            json.dump({"/a": ["xl", "pony"], "/b": "x", "/c": ["xl"], "/d": [1, 2]}, f)
        self.assertEqual(overrides.load(self.path), {"/a": ("xl", "pony")})


if __name__ == "__main__":
    unittest.main()
