import unittest

from lib_model_filter import detect
from tests.test_fixtures import load_fixture, load_manifest


def header_from(keys, shapes=None):
    shapes = shapes or {}
    return {k: {"shape": shapes.get(k, [8, 8])} for k in keys}


class TestArchFromKeys(unittest.TestCase):
    def test_flux_double_blocks(self):
        h = header_from(["model.diffusion_model.double_blocks.0.img_attn.qkv.weight"])
        self.assertEqual(detect.arch_from_keys(h), "flux")

    def test_flux_diffusers_lora(self):
        h = header_from(["transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight"])
        self.assertEqual(detect.arch_from_keys(h), "flux")

    def test_sdxl_checkpoint_has_second_conditioner(self):
        h = header_from([
            "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight",
            "conditioner.embedders.1.model.token_embedding.weight",
            "model.diffusion_model.input_blocks.0.0.weight",
        ])
        self.assertEqual(detect.arch_from_keys(h), "xl")

    def test_sdxl_lora_has_two_text_encoders(self):
        h = header_from(["lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"])
        self.assertEqual(detect.arch_from_keys(h), "xl")

    def test_sd1_lora_has_single_text_encoder(self):
        h = header_from(["lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"])
        self.assertEqual(detect.arch_from_keys(h), "sd")

    def test_unet_only_lora_uses_context_dim_2048_for_xl(self):
        key = "lora_unet_output_blocks_1_1_transformer_blocks_0_attn2_to_k.lora_down.weight"
        self.assertEqual(detect.arch_from_keys(header_from([key], {key: [32, 2048]})), "xl")

    def test_unet_only_lora_uses_context_dim_768_for_sd1(self):
        key = "lora_unet_output_blocks_1_1_transformer_blocks_0_attn2_to_k.lora_down.weight"
        self.assertEqual(detect.arch_from_keys(header_from([key], {key: [32, 768]})), "sd")

    def test_metadata_is_ignored(self):
        h = header_from(["lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight"])
        h["__metadata__"] = {"ss_base_model_version": "flux1"}
        self.assertEqual(detect.arch_from_keys(h), "xl")

    def test_empty_and_unknown_return_none(self):
        self.assertIsNone(detect.arch_from_keys({}))
        self.assertIsNone(detect.arch_from_keys({"__metadata__": {"a": "b"}}))
        self.assertIsNone(detect.arch_from_keys(header_from(["some.unrecognised.tensor.weight"])))

    def test_krea2_txtfusion_marker(self):
        # Krea 2 is a distinct TextFusionTransformer design with no
        # double_blocks/single_blocks at all -- unlike FLUX.1 Krea, an
        # ordinary Flux finetune matched by the flux markers instead. The
        # host recognises Krea 2 by this exact tensor
        # (huggingface_guess/detection.py:254).
        h = header_from(["txtfusion.projector.weight"])
        self.assertEqual(detect.arch_from_keys(h), "krea")

    def test_krea2_lora_without_the_text_part(self):
        # Every name on its own, in each spelling the host accepts.
        for key in ("diffusion_model.blocks.0.attn.wq.lora_A.weight", "diffusion_model.blocks.0.attn.wk.lora_A.weight",
                    "diffusion_model.blocks.0.attn.wv.lora_A.weight", "lora_unet_blocks_0_attn_wq.lora_down.weight",
                    "lora_unet_blocks_0_attn_wk.lora_down.weight", "lora_unet_blocks_0_attn_wv.lora_down.weight",
                    "lora_unet_txtfusion_projector.lora_down.weight",
                    "transformer.transformer_blocks.0.attn.to_gate.lora_A.weight",
                    "lycoris_transformer_blocks_0_attn_to_gate.lora_down.weight",
                    "transformer.text_fusion.projector.lora_A.weight"):
            self.assertEqual(detect.arch_from_keys(header_from([key])), "krea", key)

    def test_names_that_only_look_like_krea2(self):
        for key in ("transformer_blocks.0.attn.to_gate_logits.weight", "layers.0.attention.wq.weight",
                    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight"):
            self.assertIsNone(detect.arch_from_keys(header_from([key])), key)

    def test_lumina_cap_embedder(self):
        h = header_from(["model.diffusion_model.cap_embedder.0.weight"])
        self.assertEqual(detect.arch_from_keys(h), "lumina")

    def test_qwen_img_mod_and_txt_mod(self):
        # Uses Qwen's actual ".1" Sequential-index form, not a bare
        # "img_mod"/"txt_mod" key. Note this can't discriminate against a
        # literal revert to the old bare markers (verified: "img_mod" is a
        # substring of "img_mod.1", so both the old bare marker and the
        # new anchored one match this header) -- that regression is
        # covered by test_flux_double_stream_mod_lin_is_not_qwen instead.
        # It does fail if the anchored markers are removed outright
        # (verified: with no img_mod/txt_mod entry at all this header
        # falls through to None), so it still guards their presence.
        h = header_from([
            "transformer_blocks.0.img_mod.1.weight",
            "transformer_blocks.0.txt_mod.1.weight",
        ])
        self.assertEqual(detect.arch_from_keys(h), "qwen")

    def test_sd1_checkpoint_cond_stage_model(self):
        h = header_from([
            "cond_stage_model.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight",
        ])
        self.assertEqual(detect.arch_from_keys(h), "sd")

    def test_wan_shaped_header_is_not_mislabelled_anima(self):
        # Regression for commit e6c111e: a Wan-style block container
        # (block-indexed self_attn/cross_attn, no adaln_modulation_cross_attn
        # and no *_output_proj tensor names) must not be confidently
        # misclassified as anima -- it should fall through to None.
        h = header_from([
            "diffusion_model.blocks.0.cross_attn.k.weight",
            "diffusion_model.blocks.0.self_attn.q.weight",
            "blocks.0.modulation",
        ])
        self.assertIsNone(detect.arch_from_keys(h))

    def test_bare_dit_lora_without_unet_container_is_not_xl(self):
        # A kohya-underscored diffusion-transformer LoRA whose block index
        # reaches double digits must not be mistaken for a deep SDXL UNet
        # transformer stage just because "transformer_blocks_1" appears as
        # a substring of "transformer_blocks_10" -- it carries none of the
        # sgm/ldm UNet container names (input_blocks/output_blocks/
        # middle_block), so it must not resolve to xl.
        h = header_from(["lora_unet_transformer_blocks_10_attn_to_q.lora_down.weight"])
        self.assertNotEqual(detect.arch_from_keys(h), "xl")

    def test_flux_double_stream_mod_lin_is_not_qwen(self):
        # Flux's DoubleStreamBlock modulation is "img_mod.lin"/"txt_mod.lin",
        # never the qwen-specific ".1" Sequential index -- must not resolve
        # to qwen just because "img_mod"/"txt_mod" appear as substrings.
        # Deliberately has no "double_blocks"/"single_blocks"/
        # "single_transformer_blocks" tensor name: an earlier version of
        # this test included "double_blocks" in the header, which matched
        # first and returned "flux" without ever reaching the img_mod/
        # txt_mod markers -- making the assertion vacuously true regardless
        # of whether the anchoring fix was even present. Confirmed this
        # version actually exercises the fix: reverting to the old bare
        # ("img_mod", "qwen") / ("txt_mod", "qwen") markers makes this
        # header resolve to "qwen", which fails the assertion below.
        h = header_from([
            "model.diffusion_model.img_mod.lin.weight",
            "model.diffusion_model.txt_mod.lin.weight",
        ])
        self.assertNotEqual(detect.arch_from_keys(h), "qwen")

    def test_context_dim_arch_never_raises_on_malformed_shape(self):
        key = "lora_unet_output_blocks_1_1_transformer_blocks_0_attn2_to_k.lora_down.weight"
        try:
            result_str = detect.arch_from_keys({key: {"shape": ["a", "b"]}})
            result_none = detect.arch_from_keys({key: {"shape": [None, None]}})
        except (TypeError, ValueError) as exc:
            self.fail(f"arch_from_keys raised on a malformed shape: {exc!r}")
        self.assertIsNone(result_str)
        self.assertIsNone(result_none)

    def test_diffusers_named_unet_only_lora_with_deep_transformers_is_xl(self):
        # Slider LoRAs: no text encoder, no cross-attention, no metadata.
        for key in ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_1_attn1_to_k.alpha",
                    "unet.up_blocks.0.attentions.2.transformer_blocks.9.attn1.to_q.lora_down.weight",
                    "lora_unet_mid_block_attentions_0_transformer_blocks_3_ff_net_2.alpha"):
            self.assertEqual(detect.arch_from_keys(header_from([key])), "xl", key)

    def test_diffusers_named_lora_with_single_depth_transformers_is_not_called_xl(self):
        # SD1's transformers are one block deep, so index 0 proves nothing;
        # neither does a block index outside a UNet.
        for key in ("lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k.alpha",
                    "lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_k.alpha",
                    "lora_unet_transformer_blocks_10_attn_to_q.alpha"):
            self.assertIsNone(detect.arch_from_keys(header_from([key])), key)

    def test_corpus_is_classified_correctly(self):
        failures = []
        for name, expected in load_manifest().items():
            actual = detect.arch_from_keys(load_fixture(name))
            if actual != expected:
                failures.append(f"{name}: expected {expected}, got {actual}")
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
