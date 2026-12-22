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


FLUX_KEYS = {
    "double_blocks.0.img_attn.qkv.weight": {"shape": [8, 8]},
    "single_blocks.0.linear1.weight": {"shape": [8, 8]},
}


class TestDefinitionalOverride(unittest.TestCase):
    """Declared metadata is trusted -- except when it contradicts a marker that
    *defines* an architecture rather than merely hinting at one.

    Measured against the real library: 25 LoRAs declare ss_base_model_version
    "sd_1.5" while carrying hundreds of Flux tensors and zero SD tensors.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def make(self, name, metadata, keys):
        p = os.path.join(self.dir, name)
        header = dict(keys)
        if metadata is not None:
            header["__metadata__"] = metadata
        write_safetensors(p, header)
        return p

    def test_declared_sd_is_overridden_by_flux_structure(self):
        # The real-world case: a Flux LoRA whose trainer wrote the default
        # SD1.5 string. 456 Flux tensors, zero SD tensors.
        p = self.make("a.safetensors", {"ss_base_model_version": "sd_1.5"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_declared_krea_is_overridden_by_flux_structure(self):
        # Krea 2 and FLUX.1 Krea are different architectures (see the
        # _METADATA_PREFIXES comment in detect.py): a bare "krea" declaration
        # is Krea 2's vocabulary, and Krea 2 carries no double_blocks/
        # single_blocks at all -- so a header that declares "krea" while
        # actually carrying tensors that are *definitionally* Flux is a
        # genuine contradiction, not a refinement. Unlike klein, krea carries
        # no _ARCH_FAMILY exemption, so the tensors must win here.
        p = self.make("b.safetensors", {"ss_base_model_version": "krea"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_declared_krea_is_overridden_by_flux_structure_via_modelspec_too(self):
        p = self.make("c.safetensors", {"modelspec.architecture": "krea-dev/lora"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_krea2_txtfusion_structure_resolves_to_krea(self):
        # Krea 2 is a distinct TextFusionTransformer design (backend/nn/krea.py
        # in the host) with no double_blocks/single_blocks at all -- the host
        # recognises it by a "txtfusion.projector.weight" tensor
        # (huggingface_guess/detection.py:254). With no declared metadata to
        # contradict, tier 2 must resolve this directly to "krea".
        keys = {"txtfusion.projector.weight": {"shape": [4, 4]}}
        p = self.make("m.safetensors", None, keys)
        self.assertEqual(detect.detect_arch(p), "krea")

    def test_klein_is_not_yet_recognisable_by_tier_1(self):
        # Documents real behaviour rather than an aspiration: the tier 1
        # prefix table is evidence-driven from this library, which holds no
        # Klein, Z-Image or PiD models, so no prefix exists for them and a
        # Klein file reads as plain flux.
        #
        # This is a tripwire, not a guard test: it does NOT exercise
        # _ARCH_FAMILY's klein -> flux entry at all. arch_from_metadata
        # returns None for "klein" today (there is no "klein" prefix in
        # _METADATA_PREFIXES), so declared is None and detect_arch never
        # reaches the override branch -- it falls straight through to tier
        # 2, which independently answers "flux" from the Flux tensors alone.
        # Adding a "klein" prefix later is the only change needed for tier 1
        # to recognise it, and this test will then fail, which is the
        # point. The family guard itself is exercised separately below, by
        # temporarily patching in a "klein" prefix.
        p = self.make("c2.safetensors", {"modelspec.architecture": "klein"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_klein_family_guard_survives_flux_structure_once_declared(self):
        # Actually exercises _ARCH_FAMILY's klein -> flux entry, unlike the
        # test above: temporarily give tier 1 a "klein" prefix so
        # arch_from_metadata can return "klein" at all, then confirm a
        # Klein-declared file with Flux tensors is NOT overridden to flux.
        # Without the guard, _definitional_arch would prove "flux" from
        # double_blocks/single_blocks, contradicting "klein" and destroying
        # klein detection outright -- the same failure mode any Flux variant
        # with identical tensor naming and no definitional marker of its own
        # would hit without an _ARCH_FAMILY entry.
        original_prefixes = detect._METADATA_PREFIXES
        detect._METADATA_PREFIXES = (("klein", "klein"),) + original_prefixes
        self.addCleanup(setattr, detect, "_METADATA_PREFIXES", original_prefixes)

        p = self.make("c3.safetensors", {"modelspec.architecture": "klein"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "klein")

    def test_agreeing_declaration_is_unchanged(self):
        p = self.make("d.safetensors", {"ss_base_model_version": "flux1"}, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_non_definitional_disagreement_leaves_declaration_intact(self):
        # lora_te1_ is NOT definitional: kohya names Flux's CLIP-L encoder
        # lora_te1_ as well, so it cannot be used to override anything.
        keys = {"lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}}
        p = self.make("e.safetensors", {"ss_base_model_version": "flux1"}, keys)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_lora_te2_is_not_definitional(self):
        # kohya names Flux's T5 encoder lora_te2_, so a second text encoder
        # does not prove SDXL and must never override a declaration.
        keys = {"lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}}
        p = self.make("f.safetensors", {"ss_base_model_version": "flux1"}, keys)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_declared_sd_is_overridden_by_unet_plus_second_text_encoder(self):
        # A real case: an SDXL LoRA that declares sd_v1 while
        # carrying 216 lora_te1_, 576 lora_te2_ and 744 input_blocks tensors.
        # Neither half proves SDXL alone, but together they can only be SDXL.
        keys = {
            "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]},
            "lora_unet_input_blocks_4_1_transformer_blocks_1_attn1_to_k.lora_down.weight": {"shape": [4, 4]},
        }
        p = self.make("j.safetensors", {"ss_base_model_version": "sd_v1"}, keys)
        self.assertEqual(detect.detect_arch(p), "xl")

    def test_second_text_encoder_alone_does_not_prove_xl(self):
        # Guard on the compound rule: lora_te2_ (kohya's name for Flux's T5
        # encoder) with no sgm UNet ("input_blocks") present must not be
        # decisive on its own.
        #
        # Tested directly against _definitional_arch, deliberately with NO
        # other marker in the header. A previous version of this test ran
        # end-to-end through detect_arch with a header that ALSO included
        # "double_blocks" -- but double_blocks is itself a single,
        # definitional flux marker that _definitional_arch checks (and
        # returns on) before it ever reaches the compound rule, so that
        # version passed identically whether the compound rule correctly
        # required "input_blocks" too or was weakened to fire on lora_te2_
        # alone -- it could never actually catch the compound rule being
        # broken. This version has nothing else in the header to
        # short-circuit on, so a weakened compound rule (e.g. one that
        # dropped the "input_blocks" requirement) makes it fail.
        keys = {"lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}}
        self.assertIsNone(detect._definitional_arch(keys))

    def test_flux_marker_takes_precedence_over_compound_xl_rule(self):
        # Precedence regression: a header carrying "double_blocks" (a
        # definitional flux marker) alongside "lora_te2_" and "input_blocks"
        # (the two halves of the compound xl rule) must be proven "flux",
        # not "xl". Before the fix, _definitional_arch tested the compound
        # rule before the _DEFINITIONAL_MARKERS loop, so this exact header
        # satisfied "input_blocks" + "lora_te2_" and returned "xl" -- while
        # arch_from_keys (which checks double_blocks first) answers "flux"
        # for the very same header, so the two layers of this module
        # disagreed with each other on one input. A correct flux
        # declaration would have been wrongly overridden to xl.
        keys = {
            "double_blocks.0.img_attn.qkv.weight": {"shape": [8, 8]},
            "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]},
            "input_blocks.4.1.transformer_blocks.1.attn1.to_k.weight": {"shape": [4, 4]},
        }
        self.assertEqual(detect._definitional_arch(dict(keys)), "flux")
        self.assertEqual(detect.arch_from_keys(dict(keys)), "flux")

        # And end-to-end: a declaration that agrees with this (correct) proof
        # must not be disturbed.
        p = self.make("l.safetensors", {"ss_base_model_version": "flux1"}, keys)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_declared_sd_is_overridden_by_dual_conditioner(self):
        keys = {"conditioner.embedders.1.model.token_embedding.weight": {"shape": [8, 8]}}
        p = self.make("g.safetensors", {"ss_base_model_version": "sd_1.5"}, keys)
        self.assertEqual(detect.detect_arch(p), "xl")

    def test_override_does_not_fire_without_a_declaration(self):
        # With no declaration there is nothing to override; the normal tier 2
        # path runs and must still work.
        p = self.make("h.safetensors", None, FLUX_KEYS)
        self.assertEqual(detect.detect_arch(p), "flux")

    def test_result_stays_a_valid_label(self):
        # NB: this fixture is identical to test_declared_sd_is_overridden_by
        # _flux_structure's -- declared "sd_1.5" contradicted by Flux
        # tensors, which must be overridden to "flux". Asserting mere
        # membership in detect.ARCHS would pass even if the override
        # regressed to leave the (wrong, but still valid) declared "sd"
        # label in place, so assert the exact expected value.
        p = self.make("i.safetensors", {"ss_base_model_version": "sd_1.5"}, FLUX_KEYS)
        result = detect.detect_arch(p)
        self.assertEqual(result, "flux")
        self.assertIn(result, detect.ARCHS)


if __name__ == "__main__":
    unittest.main()
