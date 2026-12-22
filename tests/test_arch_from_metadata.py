import unittest

from lib_model_filter import detect


class TestArchFromMetadata(unittest.TestCase):
    def test_observed_sdxl_values(self):
        for value in ("sdxl_base_v1-0", "sdxl_base_v0-9", "sdxl_a1111_compat", "sdxl_", "sdxl_1.0"):
            self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": value}), "xl", value)

    def test_observed_flux_values(self):
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "flux1"}), "flux")
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "flux-1-dev/lora"}), "flux")
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "flux-dev/lora"}), "flux")

    def test_observed_sd1_values(self):
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "sd_1.5"}), "sd")
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "sd_v1"}), "sd")
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "stable-diffusion-v1/lora"}), "sd")

    def test_observed_anima_values(self):
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "anima"}), "anima")
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "anima-preview/lora"}), "anima")

    def test_modelspec_xl_is_not_confused_with_sd1(self):
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "stable-diffusion-xl-v1-base"}), "xl")
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}), "xl")

    def test_case_and_whitespace_insensitive(self):
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "  SDXL_Base_V1-0 "}), "xl")

    def test_base_model_version_wins_over_modelspec(self):
        meta = {"ss_base_model_version": "flux1", "modelspec.architecture": "stable-diffusion-xl-v1-base/lora"}
        self.assertEqual(detect.arch_from_metadata(meta), "flux")

    def test_realistic_flux_krea_identifiers_resolve_to_flux(self):
        # FLUX.1 Krea is an ordinary Flux finetune -- the host's own README
        # lists it among the plain Flux models, and its own detector
        # (huggingface_guess/detection.py) has no special case for it. A real
        # FLUX.1 Krea identifier always begins with "flux"
        # ("FLUX.1-Krea-dev", "flux1-krea", "Flux.1 Krea"), so it must
        # resolve to "flux", not to "krea" (a different, unrelated
        # architecture -- Krea 2 -- covered separately below and in
        # test_arch_from_keys.py).
        for value in ("FLUX.1-Krea-dev", "flux1-krea", "Flux.1 Krea"):
            self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": value}), "flux", value)
            self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": value}), "flux", value)

    def test_returns_none_when_absent_or_unrecognised(self):
        self.assertIsNone(detect.arch_from_metadata({}))
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": "something-new-v3"}))
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": 17}))

    def test_bare_krea_declaration_resolves_to_krea(self):
        # A real Krea 2 identifier begins with "krea" outright -- a
        # different, unrelated architecture from FLUX.1 Krea (above).
        self.assertEqual(detect.arch_from_metadata({"ss_base_model_version": "krea"}), "krea")

    def test_short_markers_do_not_match_mid_word(self):
        # A prior version of this table matched every entry via unbounded
        # substring containment rather than a plain prefix check, which made
        # short markers fire inside unrelated words: "anima" inside
        # "animatediff", "lumina" inside "illumination", "wan" inside
        # "wanted". None of those three values actually starts with the
        # marker, so plain startswith matching must resolve all three to
        # None.
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": "sd15-animatediff-v3"}))
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": "illumination-lora"}))
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": "i-wanted-this"}))

    def test_krea_must_be_a_prefix_not_merely_contained(self):
        # "xkrea" has "krea" as a substring but does not start with it, so
        # plain prefix matching must not fire.
        self.assertIsNone(detect.arch_from_metadata({"ss_base_model_version": "xkrea"}))

    def test_every_result_is_a_known_arch(self):
        # NB: asserting mere membership in detect.ARCHS (a small closed set)
        # would pass even if this mapped to the *wrong* valid architecture --
        # e.g. a typo'd ("sdxl", "sd") entry would still satisfy
        # assertIn(result, detect.ARCHS) despite being a real regression.
        # Assert the exact expected value instead, so a wrong-but-still-valid
        # label is actually caught.
        result = detect.arch_from_metadata({"ss_base_model_version": "sdxl_base_v1-0"})
        self.assertEqual(result, "xl")
        self.assertIn(result, detect.ARCHS)


if __name__ == "__main__":
    unittest.main()
