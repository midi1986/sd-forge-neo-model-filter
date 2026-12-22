import copy
import json
import logging
import types
import unittest

from lib_model_filter import patches

ARCHS = {
    "a_xl.safetensors": "xl",
    "b_flux.safetensors": "flux",
    "c_mystery.safetensors": "unknown",
    "d_xl.safetensors": "xl",
}
TITLES = ["a_xl.safetensors", "b_flux.safetensors", "c_mystery.safetensors"]


def arch_of_title(title):
    return ARCHS.get(title, "unknown")


class FakeMainEntry:
    def __init__(self):
        self.calls = 0

    def refresh_models(self):
        self.calls += 1
        return (list(TITLES), ["vae_a.safetensors"])


class TestOrderCheckpoints(unittest.TestCase):
    def test_compatible_first(self):
        result = patches.order_checkpoints(TITLES, "flux", arch_of_title, "unknown")
        self.assertEqual(self._value(result[0]), "b_flux.safetensors")

    def test_values_are_untouched_titles(self):
        result = patches.order_checkpoints(TITLES, "flux", arch_of_title, "unknown")
        self.assertEqual(sorted(self._value(r) for r in result), sorted(TITLES))

    def test_incompatible_entries_are_labelled(self):
        # NB: the title "a_xl.safetensors" already contains the substring
        # "xl", so asserting `"xl" in label` alone would pass even for an
        # unlabelled plain string -- assert the entry is actually a
        # (label, value) tuple carrying a bracketed arch tag.
        result = patches.order_checkpoints(TITLES, "flux", arch_of_title, "unknown")
        entry = next(r for r in result if self._value(r) == "a_xl.safetensors")
        self.assertIsInstance(entry, tuple)
        self.assertIn("[xl]", self._label(entry))

    def test_matching_entry_label_is_the_plain_title(self):
        result = patches.order_checkpoints(TITLES, "flux", arch_of_title, "unknown")
        entry = next(r for r in result if self._value(r) == "b_flux.safetensors")
        self.assertEqual(self._label(entry), "b_flux.safetensors")

    def test_unknown_sorts_with_matches_and_is_not_labelled(self):
        result = patches.order_checkpoints(TITLES, "flux", arch_of_title, "unknown")
        values = [self._value(r) for r in result]
        self.assertLess(values.index("c_mystery.safetensors"), values.index("a_xl.safetensors"))
        entry = next(r for r in result if self._value(r) == "c_mystery.safetensors")
        self.assertEqual(self._label(entry), "c_mystery.safetensors")

    def test_no_current_arch_returns_plain_strings_unchanged(self):
        self.assertEqual(patches.order_checkpoints(TITLES, None, arch_of_title, "unknown"), TITLES)

    def test_relative_order_is_preserved_within_each_group(self):
        # d_xl is inserted *before* a_xl so that insertion order and
        # alphabetical order diverge for the mismatched group: a stable
        # partition preserves input order ([d_xl, a_xl]), whereas a
        # regression that sorted the mismatched group alphabetically would
        # produce [a_xl, d_xl] instead -- catching that would be
        # impossible if the two titles' insertion order already matched
        # their alphabetical order (as the previous fixture did).
        titles = ["d_xl.safetensors", "b_flux.safetensors", "a_xl.safetensors"]
        result = patches.order_checkpoints(titles, "flux", arch_of_title, "unknown")
        values = [self._value(r) for r in result]
        mismatched = [v for v in values if v in ("a_xl.safetensors", "d_xl.safetensors")]
        self.assertEqual(mismatched, ["d_xl.safetensors", "a_xl.safetensors"])

    def test_relative_order_is_preserved_within_matching_group(self):
        # c_mystery is inserted *before* b_flux so that insertion order and
        # alphabetical order diverge for the matching group: a stable
        # partition preserves input order ([c_mystery, b_flux]), whereas a
        # regression that sorted the matching group alphabetically would
        # produce [b_flux, c_mystery] instead.
        titles = ["c_mystery.safetensors", "a_xl.safetensors", "b_flux.safetensors"]
        result = patches.order_checkpoints(titles, "flux", arch_of_title, "unknown")
        values = [self._value(r) for r in result]
        matching = [v for v in values if v in ("c_mystery.safetensors", "b_flux.safetensors")]
        self.assertEqual(matching, ["c_mystery.safetensors", "b_flux.safetensors"])

    def _value(self, entry):
        return entry[1] if isinstance(entry, tuple) else entry

    def _label(self, entry):
        return entry[0] if isinstance(entry, tuple) else entry


class TestLabelsPassTheHostsDefaultCheck(unittest.TestCase):
    """modules/ui_loadsave.py accepts a saved dropdown default only if
    ``value in [label for label, _ in choices]``."""

    def labels(self):
        choices = patches.order_checkpoints(
            ["one.safetensors", "two.safetensors"], "xl",
            {"one.safetensors": "xl", "two.safetensors": "flux"}.get, "unknown",
            lambda title: "pony" if title == "one.safetensors" else "")
        return [c[0] for c in choices]

    def test_a_saved_title_is_found_among_the_labels(self):
        self.assertIn("one.safetensors", self.labels())
        self.assertIn("two.safetensors", self.labels())
        self.assertNotIn("three.safetensors", self.labels())

    def test_labels_still_read_and_serialise_as_the_labelled_text(self):
        for labels in (self.labels(), copy.deepcopy(self.labels())):
            self.assertEqual(json.loads(json.dumps(labels)),
                             ["one.safetensors   [pony]", "two.safetensors   [flux]"])
            self.assertIn("one.safetensors", labels)


class TestPatchCheckpointTiles(unittest.TestCase):
    """The Refiner's dropdown is filled from shared.list_checkpoint_tiles."""

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def make(self):
        self.calls = []

        def tiles(use_short=False):
            self.calls.append(use_short)
            return list(TITLES)

        return types.SimpleNamespace(list_checkpoint_tiles=tiles)

    def test_orders_the_list_once_and_passes_arguments_on(self):
        shared = self.make()
        for _ in range(2):
            self.assertTrue(patches.patch_checkpoint_tiles(shared, lambda t: t[1:] + t[:1], self.logger))
        self.assertEqual(shared.list_checkpoint_tiles(True), TITLES[1:] + TITLES[:1])
        self.assertEqual(self.calls, [True])

    def test_failure_returns_the_hosts_list(self):
        def boom(titles):
            raise ValueError("ordering broke")

        shared = self.make()
        patches.patch_checkpoint_tiles(shared, boom, self.logger)
        self.assertEqual(shared.list_checkpoint_tiles(), TITLES)

    def test_missing_target_returns_false(self):
        self.assertFalse(patches.patch_checkpoint_tiles(types.SimpleNamespace(), lambda t: t, self.logger))


class TestPatchRefreshModels(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_wraps_and_reorders(self):
        entry = FakeMainEntry()
        self.assertTrue(patches.patch_refresh_models(entry, lambda titles: list(reversed(titles)), self.logger))
        ckpts, vaes = entry.refresh_models()
        self.assertEqual(ckpts[0], "c_mystery.safetensors")
        self.assertEqual(vaes, ["vae_a.safetensors"])

    def test_is_idempotent(self):
        # NB: FakeMainEntry.calls only counts invocations of the innermost
        # real method -- a second, un-guarded wrap still calls through to
        # it exactly once, so that counter alone cannot detect a missing
        # idempotence guard. Assert directly that the second patch call
        # left the installed wrapper object untouched.
        entry = FakeMainEntry()
        patches.patch_refresh_models(entry, lambda titles: titles, self.logger)
        wrapped_once = entry.refresh_models
        patches.patch_refresh_models(entry, lambda titles: titles, self.logger)
        self.assertIs(entry.refresh_models, wrapped_once)
        entry.refresh_models()
        self.assertEqual(entry.calls, 1)

    def test_orderer_failure_falls_back_to_host_output(self):
        entry = FakeMainEntry()

        def boom(titles):
            raise ValueError("ordering broke")

        patches.patch_refresh_models(entry, boom, self.logger)
        ckpts, _ = entry.refresh_models()
        self.assertEqual(ckpts, TITLES)

    def test_model_choices_is_ordered_on_a_host_that_has_it(self):
        """Host 2.34: the Hires-fix dropdown reads model_choices(), and
        refresh_models() returns model_choices() too. Both must be
        ordered, and ordered exactly once."""
        entry = types.SimpleNamespace()
        entry.model_choices = lambda: (list(TITLES), ["vae_a.safetensors"])
        entry.refresh_models = lambda: entry.model_choices()
        seen = []

        def order(titles):
            seen.append(list(titles))
            return list(reversed(titles))

        self.assertTrue(patches.patch_refresh_models(entry, order, self.logger))
        self.assertTrue(patches.patch_refresh_models(entry, order, self.logger))
        want = (list(reversed(TITLES)), ["vae_a.safetensors"])
        self.assertEqual(entry.model_choices(), want)
        self.assertEqual(entry.refresh_models(), want)
        self.assertEqual(seen, [TITLES, TITLES])

    def test_missing_target_returns_false(self):
        class Empty:
            pass

        self.assertFalse(patches.patch_refresh_models(Empty(), lambda t: t, self.logger))

    def test_forwards_argument_when_host_gains_a_parameter(self):
        """Simulates a host update that adds a parameter to refresh_models
        itself. The old wrapper hard-coded `def refresh_models():` (zero
        parameters) and called `original()` with no arguments -- calling
        the wrapper with any argument would raise TypeError even though the
        (updated) host function underneath would happily accept it.
        """
        class FakeMainEntryNewParam:
            def __init__(self):
                self.calls = 0

            def refresh_models(self, mode="default"):
                self.calls += 1
                return (list(TITLES), ["vae_a.safetensors"])

        entry = FakeMainEntryNewParam()
        self.assertTrue(patches.patch_refresh_models(entry, lambda titles: titles, self.logger))
        ckpts, vaes = entry.refresh_models("some-new-mode")
        self.assertEqual(sorted(ckpts), sorted(TITLES))
        self.assertEqual(vaes, ["vae_a.safetensors"])
        self.assertEqual(entry.calls, 1)

    def test_falls_back_to_raw_result_when_host_returns_three_values(self):
        """Simulates a host update that changes refresh_models' return
        shape from (checkpoints, modules) to a 3-tuple. The old wrapper did
        `checkpoints, modules = original()` OUTSIDE any try/except, so this
        would raise ValueError ("too many values to unpack") straight out
        of the wrapper instead of degrading to the host's own result.
        """
        class FakeMainEntryThreeValues:
            def __init__(self):
                self.calls = 0

            def refresh_models(self):
                self.calls += 1
                return (list(TITLES), ["vae_a.safetensors"], "unexpected-third-value")

        entry = FakeMainEntryThreeValues()
        self.assertTrue(patches.patch_refresh_models(entry, lambda titles: titles, self.logger))
        result = entry.refresh_models()
        self.assertEqual(result, (TITLES, ["vae_a.safetensors"], "unexpected-third-value"))


class TestCheckpointSubFamilyLabels(unittest.TestCase):
    # Titles are deliberately not in alphabetical order, and no label text
    # ("pony", "illustrious", "xl", "flux") is a substring of any title.
    SUB_ARCHS = {"zeta.safetensors": "xl", "alpha.safetensors": "xl", "m.safetensors": "xl", "q.safetensors": "flux"}
    SUBS = {"zeta.safetensors": "pony", "alpha.safetensors": "", "m.safetensors": "illustrious", "q.safetensors": ""}

    def arch_of(self, title):
        return self.SUB_ARCHS.get(title, "unknown")

    def sub_of(self, title):
        return self.SUBS.get(title, "")

    def test_matching_checkpoint_gets_subfamily_label(self):
        result = patches.order_checkpoints(
            ["zeta.safetensors", "alpha.safetensors"], "xl", self.arch_of, "unknown", self.sub_of)
        self.assertEqual(result, [("zeta.safetensors   [pony]", "zeta.safetensors"), "alpha.safetensors"])

    def test_mismatched_checkpoint_prefers_subfamily_label(self):
        result = patches.order_checkpoints(
            ["m.safetensors", "q.safetensors"], "flux", self.arch_of, "unknown", self.sub_of)
        self.assertEqual(result, ["q.safetensors", ("m.safetensors   [illustrious]", "m.safetensors")])

    def test_mismatched_checkpoint_without_subfamily_keeps_arch_label(self):
        result = patches.order_checkpoints(
            ["q.safetensors", "alpha.safetensors"], "xl", self.arch_of, "unknown", self.sub_of)
        self.assertEqual(result, ["alpha.safetensors", ("q.safetensors   [flux]", "q.safetensors")])

    def test_without_sub_of_title_output_is_unchanged(self):
        result = patches.order_checkpoints(
            ["zeta.safetensors", "q.safetensors", "alpha.safetensors"], "xl", self.arch_of, "unknown")
        self.assertEqual(result, ["zeta.safetensors", "alpha.safetensors", ("q.safetensors   [flux]", "q.safetensors")])

    def test_sub_of_title_raising_falls_back_to_plain_entry(self):
        def boom(title):
            raise RuntimeError("state not ready")

        result = patches.order_checkpoints(
            ["zeta.safetensors", "q.safetensors"], "xl", self.arch_of, "unknown", boom)
        self.assertEqual(result, ["zeta.safetensors", ("q.safetensors   [flux]", "q.safetensors")])

    def test_no_current_arch_still_returns_plain_strings(self):
        titles = ["zeta.safetensors", "alpha.safetensors"]
        self.assertEqual(patches.order_checkpoints(titles, None, self.arch_of, "unknown", self.sub_of), titles)

    def test_order_within_matching_group_is_stable_with_labels(self):
        result = patches.order_checkpoints(
            ["zeta.safetensors", "m.safetensors", "alpha.safetensors"], "xl", self.arch_of, "unknown", self.sub_of)
        values = [e[1] if isinstance(e, tuple) else e for e in result]
        self.assertEqual(values, ["zeta.safetensors", "m.safetensors", "alpha.safetensors"])


if __name__ == "__main__":
    unittest.main()
