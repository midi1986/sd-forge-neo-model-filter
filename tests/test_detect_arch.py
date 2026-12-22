import json
import os
import struct
import tempfile
import unittest

from lib_model_filter import detect


def write_safetensors(path, header):
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)


class TestDetectArch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_metadata_tier_wins(self):
        p = self.path("m.safetensors")
        write_safetensors(p, {"__metadata__": {"ss_base_model_version": "flux1"},
                              "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}})
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_falls_back_to_key_structure(self):
        p = self.path("k.safetensors")
        write_safetensors(p, {"lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}})
        self.assertEqual(detect.detect_arch(p), "xl")

    def test_unrecognised_returns_unknown(self):
        p = self.path("u.safetensors")
        write_safetensors(p, {"mystery.tensor.weight": {"shape": [4, 4]}})
        self.assertEqual(detect.detect_arch(p), detect.UNKNOWN)

    def test_unreadable_returns_unknown_without_raising(self):
        self.assertEqual(detect.detect_arch(self.path("absent.safetensors")), detect.UNKNOWN)

    def test_non_safetensors_returns_unknown(self):
        p = self.path("model.ckpt")
        with open(p, "wb") as f:
            f.write(b"\x80\x02}q\x00.")
        self.assertEqual(detect.detect_arch(p), detect.UNKNOWN)

    def test_result_is_always_a_valid_label(self):
        # NB: detect_arch's own last line is
        # `return arch if arch in ARCHS else UNKNOWN` -- so asserting mere
        # membership in ARCHS + (UNKNOWN,) can never fail, for any input,
        # regardless of any bug upstream (a wrong classification still lands
        # in that same set). Assert the exact expected value instead.
        p = self.path("v.safetensors")
        write_safetensors(p, {"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0"}})
        result = detect.detect_arch(p)
        self.assertEqual(result, "xl")
        self.assertIn(result, detect.ARCHS + (detect.UNKNOWN,))


if __name__ == "__main__":
    unittest.main()
