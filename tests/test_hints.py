"""Guessing a sub-family from names when Civitai has no answer."""

import json
import os
import shutil
import struct
import tempfile
import unittest

from lib_model_filter import detect, evidence, scan, subfamily


class NameHints(unittest.TestCase):
    def test_trained_on_checkpoint_name(self):
        cases = {
            "ponyDiffusionV6XL_v6StartWithThisOne.safetensors": "pony",
            "autismmixSDXL_autismmixPony": "pony",
            "waiIllustrious_v110": "illustrious",
            "illustriousXL_v01.safetensors": "illustrious",
            "noobaiXLNAIXL_epsilonPred11Version": "noobai",
            "sd_xl_base_1.0.safetensors": "sdxl",
            "sdxl_base_v1-0": "sdxl",
        }
        for name, expected in cases.items():
            self.assertEqual(subfamily.hint_from_names(name, "anything"), (expected, "metadata"), name)

    def test_noobai_wins_over_illustrious_in_one_name(self):
        self.assertEqual(subfamily.hint_from_names("noobaiIllustriousMerge", "x")[0], "noobai")

    def test_file_name_needs_a_whole_word(self):
        self.assertEqual(subfamily.hint_from_names(None, "BBQ_pony_v1"), ("pony", "filename"))
        self.assertEqual(subfamily.hint_from_names(None, "Smile Size Slider - Illustrious"), ("illustrious", "filename"))
        self.assertEqual(subfamily.hint_from_names(None, "style_IL_v2"), ("illustrious", "filename"))
        self.assertEqual(subfamily.hint_from_names(None, "thing-noobai-eps"), ("noobai", "filename"))
        self.assertEqual(subfamily.hint_from_names(None, "char.PDXL.v3"), ("pony", "filename"))

    def test_file_name_false_friends_give_nothing(self):
        for name in ("long_ponytail_v1", "ponytails", "ilya_kuvshinov_style", "detail_tweaker", "sdxl_style", "trail", ""):
            self.assertIsNone(subfamily.hint_from_names(None, name), name)

    def test_loose_file_name_matching_for_checkpoints(self):
        self.assertEqual(subfamily.hint_from_names(None, "cutiePrettyPonyModel_v10", loose_filename=True), ("pony", "filename"))
        self.assertEqual(subfamily.hint_from_names(None, "harukiMIX_IllustriousV40", loose_filename=True), ("illustrious", "filename"))
        self.assertIsNone(subfamily.hint_from_names(None, "cutiePrettyPonyModel_v10"))

    def test_metadata_wins_over_file_name(self):
        self.assertEqual(subfamily.hint_from_names("illustriousXL_v01", "my_pony_lora"), ("illustrious", "metadata"))

    def test_unhelpful_metadata_falls_through_to_file_name(self):
        self.assertEqual(subfamily.hint_from_names("someRandomMix_v3", "my_pony_lora"), ("pony", "filename"))

    def test_non_strings(self):
        self.assertIsNone(subfamily.hint_from_names(5, None))


class Choices(unittest.TestCase):
    def test_sub_families_come_first(self):
        self.assertEqual(
            subfamily.choices()[:6],
            [("xl", "pony"), ("xl", "illustrious"), ("xl", "noobai"), ("xl", "sdxl"), ("sd", "sd15"), ("flux", "flux1")],
        )

    def test_every_architecture_can_be_chosen(self):
        self.assertEqual({arch for arch, _ in subfamily.choices()}, set(detect.ARCHS))
        self.assertIn(("krea", ""), subfamily.choices())
        self.assertEqual(set(evidence.ARCH_NAMES), set(detect.ARCHS))

    def test_is_choice(self):
        self.assertTrue(subfamily.is_choice("xl", "pony"))
        self.assertFalse(subfamily.is_choice("flux", "pony"))
        self.assertFalse(subfamily.is_choice("xl", ""))
        self.assertTrue(subfamily.is_choice("krea", ""))
        self.assertFalse(subfamily.is_choice("krea", "pony"))
        self.assertFalse(subfamily.is_choice("unknown", ""))


XL_LORA_KEYS = {"lora_unet_input_blocks_4_1_transformer_blocks_1_attn2_to_k.lora_down.weight": {"dtype": "F16", "shape": [8, 2048], "data_offsets": [0, 8]}}
FLUX_LORA_KEYS = {"lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": {"dtype": "F16", "shape": [8, 8], "data_offsets": [0, 8]}}
XL_CHECKPOINT_KEYS = {
    "conditioner.embedders.1.model.ln_final.weight": {"dtype": "F16", "shape": [8], "data_offsets": [0, 8]},
    "model.diffusion_model.input_blocks.0.0.weight": {"dtype": "F16", "shape": [8], "data_offsets": [8, 16]},
}


def write_model(path, keys, metadata=None):
    header = dict(keys)
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob + b"\0" * 16)


class DetectModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.tmp, name + ".safetensors")

    def test_hint_from_training_metadata(self):
        p = self.path("whatever")
        write_model(p, XL_LORA_KEYS, {"ss_sd_model_name": "ponyDiffusionV6XL.safetensors"})
        self.assertEqual(detect.detect_model(p), ("xl", ("pony", "metadata")))

    def test_hint_from_lora_file_name(self):
        p = self.path("char_pony_v2")
        write_model(p, XL_LORA_KEYS)
        self.assertEqual(detect.detect_model(p), ("xl", ("pony", "filename")))

    def test_lora_file_name_is_matched_strictly(self):
        p = self.path("long_ponytail")
        write_model(p, XL_LORA_KEYS)
        self.assertEqual(detect.detect_model(p), ("xl", None))

    def test_checkpoint_file_name_is_matched_loosely(self):
        p = self.path("cutiePrettyPonyModel_v10")
        write_model(p, XL_CHECKPOINT_KEYS)
        self.assertEqual(detect.detect_model(p), ("xl", ("pony", "filename")))

    def test_no_hint_outside_the_sdxl_family(self):
        p = self.path("flux_pony_style")
        write_model(p, FLUX_LORA_KEYS, {"ss_sd_model_name": "ponyDiffusionV6XL"})
        self.assertEqual(detect.detect_model(p), ("flux", None))

    def test_unreadable_file(self):
        p = self.path("broken_pony")
        with open(p, "wb") as f:
            f.write(b"nope")
        self.assertEqual(detect.detect_model(p), (detect.UNKNOWN, None))

    def test_detect_arch_is_unchanged(self):
        p = self.path("char_pony_v2")
        write_model(p, XL_LORA_KEYS)
        self.assertEqual(detect.detect_arch(p), "xl")


class ScanHints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache_path = os.path.join(self.tmp, "cache", "arch_cache.json")
        self.models = os.path.join(self.tmp, "models")
        os.makedirs(self.models)
        self.pony = os.path.join(self.models, "char_pony_v2.safetensors")
        self.plain = os.path.join(self.models, "plain.safetensors")
        write_model(self.pony, XL_LORA_KEYS)
        write_model(self.plain, XL_LORA_KEYS)

    def test_scan_collects_hints(self):
        cache = scan.ArchCache(self.cache_path)
        scan.scan([self.models], cache)
        self.assertEqual(cache.snapshot_hints(), {os.path.abspath(self.pony): ("pony", "filename")})

    def test_hints_survive_a_reload(self):
        scan.scan([self.models], scan.ArchCache(self.cache_path))
        fresh = scan.ArchCache(self.cache_path)
        fresh.load()
        self.assertEqual(fresh.snapshot_hints(), {os.path.abspath(self.pony): ("pony", "filename")})

    def test_cache_from_before_hints_is_upgraded_by_the_next_scan(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.pony, "xl")          # how an older version stored it: no hint recorded
        cache.put(self.plain, "xl")
        cache.save()
        self.assertEqual(cache.snapshot_hints(), {})
        fresh = scan.ArchCache(self.cache_path)
        result = scan.scan([self.models], fresh)
        self.assertEqual(fresh.snapshot_hints(), {os.path.abspath(self.pony): ("pony", "filename")})
        self.assertEqual(sorted(result.values()), ["xl", "xl"])

    def test_a_file_checked_once_is_not_read_again(self):
        cache = scan.ArchCache(self.cache_path)
        scan.scan([self.models], cache)
        calls = []
        original = detect.detect_model
        detect.detect_model = lambda path: calls.append(path) or original(path)
        try:
            scan.scan([self.models], scan.ArchCache(self.cache_path))
        finally:
            detect.detect_model = original
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
