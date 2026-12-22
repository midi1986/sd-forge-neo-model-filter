"""The explanations shown in the card popup (lib_model_filter/evidence.py)."""

import json
import os
import struct
import tempfile
import unittest

from lib_model_filter import evidence, state, usermeta


def header(shapes, **metadata):
    result = {k: {"shape": list(v)} for k, v in shapes.items()}
    if metadata:
        result["__metadata__"] = metadata
    return result


SD_KEYS = {
    "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": (16, 768),
    "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight": (16, 768),
}
XL_KEYS = {
    "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": (16, 768),
    "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": (16, 1280),
    "lora_unet_input_blocks_4_1_transformer_blocks_1_attn2_to_k.lora_down.weight": (16, 2048),
}


class Facts(unittest.TestCase):
    def text(self, h):
        return " ".join(evidence.explain_header(h)["facts"])

    def test_sd_file(self):
        text = self.text(header(SD_KEYS))
        for part in ("768 wide", "One text encoder", "first image block"):
            self.assertIn(part, text)
        self.assertNotIn("Two text encoders", text)

    def test_xl_file(self):
        text = self.text(header(XL_KEYS))
        for part in ("2048 wide", "Two text encoders", "more than one block deep"):
            self.assertIn(part, text)
        for part in ("768 wide", "first image block", "One text encoder"):
            self.assertNotIn(part, text)

    def test_first_block_attention_in_the_original_naming(self):
        for key, expected in (("model.diffusion_model.input_blocks.1.1.transformer_blocks.0.x", True),
                              ("lora_unet_input_blocks_2_1_transformer_blocks_0_x", True),
                              ("model.diffusion_model.input_blocks.11.1.transformer_blocks.0.x", False),
                              ("lora_unet_input_blocks_4_1_transformer_blocks_0_x", False)):
            text = self.text(header({"cond_stage_model.x": (1, 1), key: (1, 1)}))
            self.assertEqual("first image block" in text, expected, key)

    def test_combined_file_is_explained_as_xl_and_says_what_else_it_holds(self):
        result = evidence.explain_header(header({**SD_KEYS, **XL_KEYS}))
        self.assertIn("2048 wide", " ".join(result["facts"]))
        self.assertNotIn("768 wide", " ".join(result["facts"]))
        self.assertIn("also contains a set of SD 1.5 layers", " ".join(result["notes"]))
        self.assertEqual(evidence.explain_header(header(XL_KEYS))["notes"], [])

    def test_a_width_is_only_mentioned_when_the_file_has_it(self):
        keys = dict(XL_KEYS)
        keys["lora_unet_input_blocks_4_1_transformer_blocks_1_attn2_to_k.lora_down.weight"] = (16, 768)
        text = self.text(header(keys))
        self.assertNotIn("wide", text)
        self.assertIn("Two text encoders", text)

    def test_other_architectures_name_the_layers_that_gave_them_away(self):
        text = self.text(header({"lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": (16, 3072)}))
        self.assertIn('"double_blocks"', text)
        self.assertIn("Flux", text)

    def test_declared_only(self):
        result = evidence.explain_header(header({"x.weight": (1, 1)}, ss_base_model_version="sdxl_base_v1-0"))
        self.assertEqual(result["facts"], ['Its training info says "sdxl_base_v1-0".'])

    def test_wrong_training_info_is_a_note(self):
        h = header({"lora_unet_double_blocks_0_img_attn_proj.lora_down.weight": (16, 3072)}, ss_base_model_version="sd_1.5")
        result = evidence.explain_header(h)
        self.assertIn('says "sd_1.5"', " ".join(result["notes"]))
        self.assertNotIn("sd_1.5", " ".join(result["facts"]))

    def test_klein_is_not_reported_as_a_contradiction_of_flux(self):
        h = header({"double_blocks.0.x": (1, 1)}, **{"modelspec.architecture": "klein"})
        self.assertEqual(evidence.explain_header(h)["notes"], [])

    def test_trained_on_is_a_bare_file_name(self):
        for raw in ("/workspace/a/base.safetensors", "D:\\m\\base.safetensors", "base.safetensors"):
            self.assertEqual(evidence.explain_header(header(XL_KEYS, ss_sd_model_name=raw))["trained_on"], "base.safetensors")
        self.assertIsNone(evidence.explain_header(header(XL_KEYS))["trained_on"])

    def test_nothing_recognised_and_junk(self):
        for junk in (header({"x": (1,)}), {}, None, {"__metadata__": 5, "x": 7}):
            result = evidence.explain_header(junk)
            self.assertEqual((result["facts"], result["notes"], result["trained_on"]), ([], [], None))


def known(**changes):
    result = {"arch": "sd", "subarch": "", "source": "", "structural_arch": "sd",
              "base_model": None, "hint": None, "override": None}
    result.update(changes)
    return result


class Notes(unittest.TestCase):
    def notes(self, preset=None, **changes):
        return " ".join(evidence.contradictions(known(**changes), preset))

    def test_civitai_contradicting_the_file(self):
        text = self.notes(base_model="Illustrious")
        self.assertIn('Civitai lists it as "Illustrious"', text)
        self.assertIn("SD 1.5", text)

    def test_civitai_agreeing_or_saying_something_unlisted(self):
        self.assertEqual(self.notes(base_model="SD 1.5"), "")
        self.assertEqual(self.notes(base_model="Other"), "")
        self.assertEqual(self.notes(base_model="Flux.1 D", structural_arch="klein"), "")

    def test_preset_contradicting_the_file(self):
        self.assertIn("preset saved for it in Forge is SDXL", self.notes(preset="xl"))
        self.assertEqual(self.notes(preset="sd"), "")
        self.assertEqual(self.notes(preset=None), "")

    def test_manual_choice_contradicting_the_file(self):
        self.assertIn("by hand", self.notes(override=["xl", "illustrious"]))
        self.assertEqual(self.notes(override=["sd", "sd15"]), "")

    def test_nothing_is_contradicted_when_the_file_says_nothing(self):
        self.assertEqual(self.notes(preset="xl", structural_arch="unknown", base_model="Pony", override=["xl", "pony"]), "")


class UnknownSubfamily(unittest.TestCase):
    def test_reasons(self):
        reason = lambda **c: evidence.why_no_subfamily(known(**c))
        self.assertIn("does not fit the file", reason(base_model="Illustrious"))
        self.assertIn('only says "Pony V7"', reason(arch="xl", structural_arch="xl", base_model="Pony V7"))
        self.assertIn("no Civitai answer", reason())
        self.assertIn("names give no hint", reason(arch="xl", structural_arch="xl"))
        self.assertIn("switched off", reason(arch="xl", structural_arch="xl", hint=["pony", "filename"]))

    def test_silent_when_known_or_not_split(self):
        self.assertIsNone(evidence.why_no_subfamily(known(subarch="sd15")))
        self.assertIsNone(evidence.why_no_subfamily(known(arch="anima", structural_arch="anima")))


class FromDisk(unittest.TestCase):
    """A real file with a real sidecar, through the endpoint."""

    def test_info_endpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "snake.safetensors")
            raw = json.dumps({k: {"dtype": "F32", "shape": v, "data_offsets": [0, 0]} for k, v in SD_KEYS.items()}).encode()
            with open(path, "wb") as f:
                f.write(struct.pack("<Q", len(raw)) + raw)
            sidecar = os.path.join(folder, "snake.json")
            with open(sidecar, "w", encoding="utf8") as f:
                json.dump({"sd version": "xl"}, f)
            with open(sidecar, "rb") as f:
                before = f.read()

            current = state.FilterState()
            current.set_archs({path: "sd"})
            current.seed_base_models({path: "Illustrious"})
            current.set_filter_config_provider(lambda: (False, "Mixed", {}, True))
            routes = {}

            class App:
                def get(self, url):
                    return lambda fn: routes.setdefault(url, fn)
                post = get

            state.register_routes(App(), current)
            result = routes["/sd-forge-model-filter/info"](path=path)
            self.assertIn("768 wide", " ".join(result["evidence"]["facts"]))
            notes = " ".join(result["evidence"]["notes"])
            self.assertIn("Illustrious", notes)
            self.assertIn("SDXL", notes)
            self.assertIn("does not fit the file", result["evidence"]["no_subfamily"])
            with open(sidecar, "rb") as f:
                self.assertEqual(f.read(), before)

    def test_missing_file_is_not_an_error(self):
        result = evidence.explain("/nowhere/x.safetensors", known())
        self.assertEqual((result["facts"], result["notes"]), ([], []))

    def test_read_preset(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.safetensors")
            for content, expected in (('{"sd version": "xl"}', "xl"), ('{"sd_arch": "flux"}', "flux"),
                                      ('{"sd version": "Unknown"}', None), ('{"sd version": 3}', None),
                                      ("not json", None), ("[]", None)):
                with open(os.path.join(folder, "m.json"), "w", encoding="utf8") as f:
                    f.write(content)
                self.assertEqual(usermeta.read_preset(path), expected, content)
            self.assertIsNone(usermeta.read_preset(os.path.join(folder, "other.safetensors")))


if __name__ == "__main__":
    unittest.main()
