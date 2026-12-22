import unittest

from lib_model_filter import subfamily


class FromBaseModel(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(subfamily.from_base_model("Pony"), ("xl", "pony"))
        self.assertEqual(subfamily.from_base_model("Illustrious"), ("xl", "illustrious"))
        self.assertEqual(subfamily.from_base_model("NoobAI"), ("xl", "noobai"))
        for v in ("SDXL 1.0", "SDXL 0.9", "SDXL Lightning", "SDXL Hyper", "SDXL Turbo", "SDXL Distilled"):
            self.assertEqual(subfamily.from_base_model(v), ("xl", "sdxl"), v)
        self.assertEqual(subfamily.from_base_model("SD 1.5"), ("sd", "sd15"))
        self.assertEqual(subfamily.from_base_model("Flux.1 D"), ("flux", "flux1"))
        self.assertEqual(subfamily.from_base_model("  pony "), ("xl", "pony"))

    def test_unlisted_values(self):
        for v in (None, "", "Other", "Pony V7", 7):
            self.assertIsNone(subfamily.from_base_model(v), v)


class Resolve(unittest.TestCase):
    def test_agreement_keeps_subfamily(self):
        self.assertEqual(subfamily.resolve("xl", "Pony"), ("xl", "pony"))

    def test_contradiction_drops_subfamily(self):
        self.assertEqual(subfamily.resolve("flux", "Pony"), ("flux", ""))

    def test_unknown_structure_takes_civitai_arch(self):
        self.assertEqual(subfamily.resolve("unknown", "Illustrious"), ("xl", "illustrious"))

    def test_nothing_known(self):
        self.assertEqual(subfamily.resolve("unknown", None), ("unknown", ""))
        self.assertEqual(subfamily.resolve("xl", "Other"), ("xl", ""))


class ParseCompat(unittest.TestCase):
    def test_default_table(self):
        t = subfamily.parse_compat(subfamily.DEFAULT_COMPAT_TEXT)
        self.assertEqual(t["sdxl"], frozenset({"sdxl"}))
        self.assertEqual(t["pony"], frozenset({"pony", "sdxl"}))
        self.assertEqual(t["illustrious"], frozenset({"illustrious", "noobai", "sdxl", "pony"}))
        self.assertEqual(t["noobai"], frozenset({"noobai", "illustrious", "sdxl"}))

    def test_junk_case_and_whitespace(self):
        t = subfamily.parse_compat("  PONY :  SDXL ,, Illustrious \nno colon here\n: orphan\n\n")
        self.assertEqual(t, {"pony": frozenset({"pony", "sdxl", "illustrious"})})

    def test_empty_and_non_string(self):
        self.assertEqual(subfamily.parse_compat(""), {})
        self.assertEqual(subfamily.parse_compat(None), {})


class Matching(unittest.TestCase):
    def setUp(self):
        self.t = subfamily.parse_compat(subfamily.DEFAULT_COMPAT_TEXT)

    def test_mixed_uses_table(self):
        self.assertEqual(sorted(subfamily.matching_subfamilies("pony", "Mixed", self.t)), ["pony", "sdxl"])

    def test_mixed_unlisted_checkpoint_matches_itself(self):
        self.assertEqual(subfamily.matching_subfamilies("flux1", "Mixed", self.t), ["flux1"])

    def test_strict_ignores_table(self):
        self.assertEqual(subfamily.matching_subfamilies("pony", "Strict", self.t), ["pony"])

    def test_family_and_unknown_mean_no_split(self):
        self.assertIsNone(subfamily.matching_subfamilies("pony", "Family", self.t))
        self.assertIsNone(subfamily.matching_subfamilies("", "Mixed", self.t))

    def test_unrecognised_mode_falls_back_to_mixed(self):
        self.assertEqual(sorted(subfamily.matching_subfamilies("pony", "bogus", self.t)), ["pony", "sdxl"])


if __name__ == "__main__":
    unittest.main()
