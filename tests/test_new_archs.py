"""Qwen-Image 2.1 and MOSS-Image, the two presets the host added after
this extension was written. Markers are taken from the host's own
checkpoint detection (modules_forge/packages/huggingface_guess/detection.py)."""

import unittest

from lib_model_filter import detect


def header(*names, metadata=None):
    out = {name: {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 4]} for name in names}
    if metadata is not None:
        out["__metadata__"] = metadata
    return out


QWEN21 = (
    "model.diffusion_model.txt_in.text_norm.weight",
    "model.diffusion_model.modulation.1.weight",
    "model.diffusion_model.transformer_blocks.0.attn.norm_q.weight",
    "model.diffusion_model.img_in.weight",
    "model.diffusion_model.proj_out.weight",
    "model.diffusion_model.transformer_blocks.0.img_mlp.gate_up.weight",
)
MOSS = (
    "model.diffusion_model.shared_block_modulation.weight",
    "model.diffusion_model.layers.0.proj.ffn_up_gate.weight",
)
QWEN = (
    "model.diffusion_model.txt_norm.weight",
    "model.diffusion_model.transformer_blocks.0.img_mod.1.weight",
)


class NewArchitectures(unittest.TestCase):
    def test_both_are_known_architectures(self):
        self.assertIn("qwen21", detect.ARCHS)
        self.assertIn("moss", detect.ARCHS)

    def test_qwen21_checkpoint(self):
        self.assertEqual(detect.arch_from_keys(header(*QWEN21)), "qwen21")

    def test_qwen21_without_prefix(self):
        self.assertEqual(detect.arch_from_keys(header(*(k.replace("model.diffusion_model.", "") for k in QWEN21))), "qwen21")

    def test_moss_checkpoint(self):
        self.assertEqual(detect.arch_from_keys(header(*MOSS)), "moss")

    def test_original_qwen_is_still_qwen(self):
        self.assertEqual(detect.arch_from_keys(header(*QWEN)), "qwen")

    def test_qwen21_is_not_mistaken_for_qwen_when_it_also_has_img_mod(self):
        # Ordering guard: a 2.1 file that also carried the original's
        # modulation naming must still be recognised as 2.1.
        both = QWEN21 + ("model.diffusion_model.transformer_blocks.0.img_mod.1.weight",)
        self.assertEqual(detect.arch_from_keys(header(*both)), "qwen21")

    def test_kohya_style_lora_keys(self):
        self.assertEqual(
            detect.arch_from_keys(header("lora_unet_transformer_blocks_0_img_mlp_gate_up.lora_down.weight")), "qwen21")
        self.assertEqual(
            detect.arch_from_keys(header("lora_unet_layers_0_proj_ffn_up_gate.lora_down.weight")), "moss")

    def test_declared_moss(self):
        self.assertEqual(detect.arch_from_metadata({"modelspec.architecture": "moss-image"}), "moss")


if __name__ == "__main__":
    unittest.main()
