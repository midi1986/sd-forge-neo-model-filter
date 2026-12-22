import unittest

from lib_model_filter import autopreset

# Host 2.34 and later: a preset is a named entry with an architecture, and
# several presets can share one.
PRESETS = {"SD1": "sd", "SDXL": "xl", "SDXL Lightning": "xl", "Flux.1-Dev": "flux", "Anima": "anima"}
FLUX = "F/flux_dev.safetensors"


def plan(arch, preset, checkpoint=FLUX, memory=None):
    return autopreset.plan_switch(arch, preset, PRESETS, checkpoint, memory or autopreset.new_memory())


class PlanSwitch(unittest.TestCase):
    def test_switches_to_a_preset_name_not_an_architecture(self):
        result = plan("flux", "SDXL")
        self.assertEqual(result["preset"], "Flux.1-Dev")
        # The new preset must come up with the checkpoint the user just
        # picked, not with whatever it remembered from last time.
        self.assertEqual(result["checkpoints"], {"Flux.1-Dev": FLUX})

    def test_gives_the_old_preset_its_own_checkpoint_back(self):
        # The host stored the flux checkpoint as the SDXL preset's
        # checkpoint the moment it was picked. Without undoing that, going
        # back to that preset later would load the flux checkpoint again.
        memory = autopreset.new_memory()
        autopreset.remember(memory, "xl", "SDXL", PRESETS, "X/pony.safetensors")
        self.assertEqual(plan("flux", "SDXL", memory=memory)["checkpoints"],
                         {"Flux.1-Dev": FLUX, "SDXL": "X/pony.safetensors"})

    def test_old_preset_is_left_alone_when_nothing_is_remembered_for_it(self):
        memory = autopreset.new_memory()
        autopreset.remember(memory, "sd", "SD1", PRESETS, "S/x.safetensors")
        self.assertEqual(plan("flux", "SDXL", memory=memory)["checkpoints"], {"Flux.1-Dev": FLUX})

    def test_any_preset_of_the_right_architecture_is_a_match(self):
        self.assertIsNone(plan("xl", "SDXL Lightning", "X/a.safetensors"))

    def test_prefers_the_preset_last_used_for_that_architecture(self):
        self.assertEqual(plan("xl", "Flux.1-Dev", "X/a.safetensors")["preset"], "SDXL")
        memory = autopreset.new_memory()
        autopreset.remember(memory, "xl", "SDXL Lightning", PRESETS, "X/a.safetensors")
        self.assertEqual(plan("xl", "Flux.1-Dev", "X/a.safetensors", memory)["preset"], "SDXL Lightning")

    def test_a_remembered_preset_that_was_deleted_is_not_used(self):
        memory = autopreset.new_memory()
        autopreset.remember(memory, "xl", "Gone", {"Gone": "xl"}, "X/a.safetensors")
        self.assertEqual(plan("xl", "Flux.1-Dev", "X/a.safetensors", memory)["preset"], "SDXL")

    def test_nothing_to_do(self):
        for arch, preset, checkpoint in (
            ("xl", "SDXL", "X/a.safetensors"),          # already matching
            (None, "SDXL", "X/a.safetensors"),          # architecture unknown
            ("unknown", "SDXL", "X/a.safetensors"),
            ("qwen", "SDXL", "Q/a.safetensors"),        # no preset for it
            ("flux", "SDXL", ""),                       # no checkpoint selected
            ("flux", "SDXL", None),
            ("flux", None, "F/a.safetensors"),
            ("flux", "Not A Preset", "F/a.safetensors"),
        ):
            self.assertIsNone(plan(arch, preset, checkpoint), (arch, preset, checkpoint))


class Remember(unittest.TestCase):
    def test_remembers_only_while_checkpoint_and_preset_agree(self):
        memory = autopreset.new_memory()
        autopreset.remember(memory, "xl", "SDXL", PRESETS, "X/pony.safetensors")
        autopreset.remember(memory, "flux", "SDXL", PRESETS, FLUX)
        self.assertEqual(memory, {"checkpoints": {"SDXL": "X/pony.safetensors"}, "presets": {"xl": "SDXL"}})

    def test_ignores_missing_values(self):
        memory = autopreset.new_memory()
        autopreset.remember(memory, None, "SDXL", PRESETS, "X/a.safetensors")
        autopreset.remember(memory, "xl", "SDXL", PRESETS, "")
        autopreset.remember(memory, "xl", None, PRESETS, "X/a.safetensors")
        self.assertEqual(memory, autopreset.new_memory())


if __name__ == "__main__":
    unittest.main()
