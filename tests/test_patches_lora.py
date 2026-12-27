import logging
import unittest

from lib_model_filter import patches


class FakePage:
    def __init__(self, name="lora"):
        self.name = name
        self.calls = 0

    def create_item(self, name, index=None, enable_filter=True):
        self.calls += 1
        return {"name": name, "filename": f"/models/Lora/{name}.safetensors", "sort_keys": {"default": index}}


class BrokenPage(FakePage):
    def create_item(self, name, index=None, enable_filter=True):
        raise RuntimeError("host changed")


def arch_for(path):
    return "flux" if "flux" in path else "xl"


class FakeUiExtraNetworksModule:
    """Stands in for the host's modules.ui_extra_networks: a mutable
    ``extra_pages`` list plus a ``register_page`` function that appends
    to it, mirroring ``ui_extra_networks.register_page`` (append then
    return) closely enough to exercise our wrap around it.
    """

    def __init__(self):
        self.extra_pages = []

    def register_page(self, page):
        self.extra_pages.append(page)


class FolderSortKey(unittest.TestCase):
    def check(self, wanted):
        """``wanted`` in order; every folder's models must come out together."""
        keys = [patches.folder_sort_key(p) for p in wanted]
        self.assertEqual([wanted[keys.index(k)] for k in sorted(keys)], wanted)

    def test_a_folders_models_stay_together_before_its_subfolders(self):
        self.check(["/m/Lora/a.safetensors", "/m/Lora/z.safetensors",
                    "/m/Lora/chars/b.safetensors", "/m/Lora/chars/y.safetensors",
                    "/m/Lora/chars/m/1.safetensors", "/m/Lora/chars 2/a.safetensors",
                    "/m/Lora/chars-old/a.safetensors", "/m/Lora/Styles/a.safetensors"])

    def test_names_as_a_person_would_sort_them(self):
        self.check(["/m/v2.safetensors", "/m/V2 b.safetensors", "/m/v2-b.safetensors", "/m/v10.safetensors",
                    "/m/x 2/a.safetensors", "/m/x 010/a.safetensors"])

    def test_windows_paths_and_the_folder_part(self):
        key = patches.folder_sort_key("D:\\models/Lora\\Chars\\Name.v1.safetensors")
        self.assertEqual(key.split("\t")[0], "d:\nmodels\nlora\nchars")
        self.assertEqual(key.split("\t")[1:], ["name.v000000000001", ".safetensors"])

    def test_the_heading(self):
        roots = ["/m/Lora", "/other/Lo"]
        for path, label in (("/m/Lora/a.safetensors", "Lora"), ("/m/Lora/Chars/Old/a.safetensors", "Chars/Old"),
                            ("/other/Lo/X/a.safetensors", "X"), ("/m/Lora2/a.safetensors", "Lora2")):
            self.assertEqual(patches.folder_label(path, roots), label)

    def test_a_page_without_folders_keeps_its_tags(self):
        page = FakePage()
        page.allowed_directories_for_previews = lambda: 1 / 0
        patches.patch_lora_page([page], arch_for, logging.getLogger("test-model-filter"))
        with self.assertLogs("test-model-filter", "WARNING"):
            keys = page.create_item("thing")["sort_keys"]
        self.assertEqual((keys["arch"], "folder" in keys, "dir" in keys), ("xl", True, False))

    def test_every_card_gets_it(self):
        page = FakePage()
        page.allowed_directories_for_previews = lambda: ["/models/Lora"]
        patches.patch_lora_page([page], arch_for, logging.getLogger("test-model-filter"))
        item = page.create_item("thing", index=3)
        self.assertEqual(item["sort_keys"]["folder"], patches.folder_sort_key("/models/Lora/thing.safetensors"))
        self.assertEqual(item["sort_keys"]["dir"], "Lora")


class TestPatchLoraPage(unittest.TestCase):
    """Tests for the low-level, single-shot helper: given a snapshot of
    the pages list, wrap the lora page found in it right now."""

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_injects_arch_into_sort_keys(self):
        page = FakePage()
        self.assertTrue(patches.patch_lora_page([page], arch_for, self.logger))
        item = page.create_item("thing", index=3)
        self.assertEqual(item["sort_keys"]["arch"], "xl")

    def test_preserves_existing_sort_keys(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger)
        self.assertEqual(page.create_item("thing", index=3)["sort_keys"]["default"], 3)

    def test_uses_the_items_own_filename(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger)
        self.assertEqual(page.create_item("flux_style")["sort_keys"]["arch"], "flux")

    def test_uses_filename_not_name_when_they_diverge(self):
        """FakePage's default filename embeds `name`, so the test above
        would pass even if the implementation keyed off item["name"]
        instead of item["filename"] -- "flux_style" contains "flux"
        either way. Use a page whose display name and file path
        deliberately disagree to actually pin down which field is used.
        """
        page = FakePage()
        page.create_item = lambda name, index=None, enable_filter=True: {
            "name": "innocuous_display_name",
            "filename": "/models/Lora/flux_checkpoint.safetensors",
            "sort_keys": {},
        }
        patches.patch_lora_page([page], arch_for, self.logger)
        item = page.create_item("innocuous_display_name")
        self.assertEqual(item["sort_keys"]["arch"], "flux")

    def test_ignores_pages_that_are_not_model_pages(self):
        page = FakePage(name="textual inversion")
        self.assertFalse(patches.patch_lora_page([page], arch_for, self.logger))
        self.assertNotIn("arch", page.create_item("thing")["sort_keys"])

    def test_returns_false_when_no_pages(self):
        self.assertFalse(patches.patch_lora_page([], arch_for, self.logger))

    def test_is_idempotent(self):
        """A plain equality check on the final value is not enough here:
        arch_for("...") returns the same string whether create_item was
        wrapped once or twice, so a double-wrap regression would not
        show up in the output value at all. Count calls to arch_for
        instead -- that is the only observable difference.
        """
        page = FakePage()
        calls = []

        def counting_arch_for(path):
            calls.append(path)
            return "xl"

        patches.patch_lora_page([page], counting_arch_for, self.logger)
        patches.patch_lora_page([page], counting_arch_for, self.logger)
        item = page.create_item("thing")
        self.assertEqual(item["sort_keys"]["arch"], "xl")
        self.assertEqual(len(calls), 1)

    def test_host_exception_propagates_unchanged(self):
        page = BrokenPage()
        patches.patch_lora_page([page], arch_for, self.logger)
        with self.assertRaises(RuntimeError):
            page.create_item("thing")

    def test_none_item_passes_through(self):
        page = FakePage()
        page.create_item = lambda name, index=None, enable_filter=True: None
        patches.patch_lora_page([page], arch_for, self.logger)
        self.assertIsNone(page.create_item("thing"))

    def test_detector_failure_does_not_break_the_item(self):
        page = FakePage()

        def boom(path):
            raise ValueError("detector broke")

        patches.patch_lora_page([page], boom, self.logger)
        item = page.create_item("thing")
        self.assertIsNotNone(item)
        self.assertNotIn("arch", item["sort_keys"])

    def test_forwards_new_keyword_argument_the_host_added(self):
        """Simulates a host update that adds a new keyword argument to
        create_item. The old wrapper hard-coded (name, index=None,
        enable_filter=True) and would raise TypeError on any extra keyword
        -- forwarding *args/**kwargs must accept it and still tag the item.
        """
        class FakePageNewKwarg(FakePage):
            def create_item(self, name, index=None, enable_filter=True, category=None):
                self.calls += 1
                return {"name": name, "filename": f"/models/Lora/{name}.safetensors", "sort_keys": {}}

        page = FakePageNewKwarg()
        patches.patch_lora_page([page], arch_for, self.logger)
        item = page.create_item("thing", index=3, category="new-host-feature")
        self.assertEqual(item["sort_keys"]["arch"], "xl")

    def test_still_works_when_host_removes_enable_filter_param(self):
        """Simulates a host update that drops enable_filter from create_item
        entirely. The old wrapper called
        original(name, index=index, enable_filter=enable_filter)
        unconditionally, which would raise TypeError once the host's own
        create_item no longer accepts that keyword.
        """
        class FakePageNoEnableFilter(FakePage):
            def create_item(self, name, index=None):
                self.calls += 1
                return {"name": name, "filename": f"/models/Lora/{name}.safetensors", "sort_keys": {}}

        page = FakePageNoEnableFilter()
        patches.patch_lora_page([page], arch_for, self.logger)
        item = page.create_item("thing", index=3)
        self.assertEqual(item["sort_keys"]["arch"], "xl")


class TestInstallLoraArchTagging(unittest.TestCase):
    """Tests for the order-independent installer.

    The host's builtin LoRA extension registers its page (via
    ``ui_extra_networks.register_page``) from inside its own
    ``before_ui`` callback -- and depending on registration order that
    callback can run before *or* after ours. So installation cannot rely
    on ``extra_pages`` already containing the lora page; it must also
    intercept future registrations.
    """

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_tags_page_already_present_at_install_time(self):
        module = FakeUiExtraNetworksModule()
        module.register_page(FakePage())

        self.assertTrue(patches.install_lora_arch_tagging(module, arch_for, self.logger))

        item = module.extra_pages[0].create_item("thing", index=3)
        self.assertEqual(item["sort_keys"]["arch"], "xl")

    def test_tags_page_registered_after_install_the_ordering_regression(self):
        """The real-world sequence: our install runs while extra_pages is
        still empty, and only afterwards does the builtin LoRA
        extension's own before_ui callback call register_page. A patch
        that only reads extra_pages once at install time -- which is
        what an ordering-naive implementation would do -- would see
        nothing and silently tag nothing, ever. This test is the one
        that would have caught that defect.
        """
        module = FakeUiExtraNetworksModule()
        self.assertEqual(module.extra_pages, [])

        self.assertTrue(patches.install_lora_arch_tagging(module, arch_for, self.logger))

        # Simulates sd_forge_lora's before_ui() running afterwards.
        module.register_page(FakePage())

        self.assertEqual(len(module.extra_pages), 1)
        item = module.extra_pages[0].create_item("flux_style")
        self.assertEqual(item["sort_keys"]["arch"], "flux")

    def test_ignores_non_lora_pages_registered_later(self):
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        module.register_page(FakePage(name="textual inversion"))

        item = module.extra_pages[0].create_item("thing")
        self.assertNotIn("arch", item["sort_keys"])

    def test_register_page_still_registers_the_page(self):
        """The wrap must delegate to the original register_page: the
        page must still end up in extra_pages, tagged or not."""
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        page = FakePage()
        module.register_page(page)

        self.assertIn(page, module.extra_pages)

    def test_install_is_idempotent_does_not_double_wrap_register_page(self):
        """Chained wraps of register_page would still register a page
        exactly once (each layer calls through to the one before it
        exactly once), so counting extra_pages would not reveal a
        double-wrap here. The real, checkable guarantee is that a
        second install does not add another layer at all: register_page
        must be the *same object* after both installs.
        """
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)
        wrapped_once = module.register_page

        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        self.assertIs(module.register_page, wrapped_once)

    def test_install_twice_does_not_double_wrap_an_existing_page(self):
        """As with test_is_idempotent above, a double-wrapped
        create_item still produces the same final value, so this counts
        arch_for calls to actually detect a double wrap.
        """
        module = FakeUiExtraNetworksModule()
        module.register_page(FakePage())
        calls = []

        def counting_arch_for(path):
            calls.append(path)
            return "xl"

        patches.install_lora_arch_tagging(module, counting_arch_for, self.logger)
        patches.install_lora_arch_tagging(module, counting_arch_for, self.logger)

        page = module.extra_pages[0]
        item = page.create_item("thing", index=3)
        self.assertEqual(item["sort_keys"]["arch"], "xl")
        self.assertEqual(item["sort_keys"]["default"], 3)
        self.assertEqual(len(calls), 1)

    def test_returns_false_when_module_has_no_extra_pages(self):
        class BrokenModule:
            pass

        self.assertFalse(patches.install_lora_arch_tagging(BrokenModule(), arch_for, self.logger))

    def test_returns_false_when_module_has_no_register_page(self):
        class ModuleWithoutRegister:
            def __init__(self):
                self.extra_pages = []

        self.assertFalse(
            patches.install_lora_arch_tagging(ModuleWithoutRegister(), arch_for, self.logger)
        )

    def test_host_exception_from_create_item_propagates_unchanged(self):
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        page = BrokenPage()
        module.register_page(page)

        with self.assertRaises(RuntimeError):
            page.create_item("thing")

    def test_register_page_host_exception_propagates_unchanged(self):
        """Our wrap must not swallow a failure in the host's own
        register_page -- only our added tagging logic is guarded."""

        class BadModule:
            def __init__(self):
                self.extra_pages = []

            def register_page(self, page):
                raise RuntimeError("host changed shape")

        module = BadModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        with self.assertRaises(RuntimeError):
            module.register_page(FakePage())

    def test_detector_failure_does_not_break_a_newly_registered_item(self):
        module = FakeUiExtraNetworksModule()

        def boom(path):
            raise ValueError("detector broke")

        patches.install_lora_arch_tagging(module, boom, self.logger)
        module.register_page(FakePage())

        item = module.extra_pages[0].create_item("thing")
        self.assertIsNotNone(item)
        self.assertNotIn("arch", item["sort_keys"])

    def test_register_page_tolerates_new_keyword_argument_the_host_added(self):
        """Simulates a host update that adds a parameter to register_page.
        The old wrapper hard-coded `def register_page(page):` and called
        `original_register_page(page)` -- both would raise TypeError once
        some caller (present or future) passes the new argument.
        """
        class ModuleNewRegisterSig:
            def __init__(self):
                self.extra_pages = []

            def register_page(self, page, category=None):
                self.extra_pages.append(page)

        module = ModuleNewRegisterSig()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)

        module.register_page(FakePage(), category="new-host-feature")

        self.assertEqual(len(module.extra_pages), 1)
        item = module.extra_pages[0].create_item("flux_style")
        self.assertEqual(item["sort_keys"]["arch"], "flux")


class TestSubarchTagging(unittest.TestCase):
    """Sub-family tagging rides on the same create_item wrap as the
    architecture tag, and must never cost that tag."""

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def _divergent_page(self):
        # Display name and file path deliberately share no substring, so
        # reading item["name"] instead of item["filename"] cannot pass.
        page = FakePage()
        page.create_item = lambda name, index=None, enable_filter=True: {
            "name": "alpha",
            "filename": "/x/OTHER.safetensors",
            "sort_keys": {},
        }
        return page

    def test_subarch_tag_added_from_filename(self):
        seen = []

        def subarch_for(path):
            seen.append(path)
            return "pony" if path == "/x/OTHER.safetensors" else "wrong"

        page = self._divergent_page()
        patches.patch_lora_page([page], arch_for, self.logger, subarch_for)
        item = page.create_item("alpha")
        self.assertEqual(seen, ["/x/OTHER.safetensors"])
        self.assertEqual(item["sort_keys"]["subarch"], "pony")
        self.assertEqual(item["sort_keys"]["arch"], "xl")

    def test_no_subarch_key_when_empty(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "")
        self.assertNotIn("subarch", page.create_item("thing")["sort_keys"])

    def test_no_subarch_key_when_not_supplied(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger)
        self.assertNotIn("subarch", page.create_item("thing")["sort_keys"])

    def test_subarch_failure_keeps_arch_tag(self):
        def boom(path):
            raise RuntimeError("state not ready")

        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger, boom)
        item = page.create_item("flux_style")
        self.assertEqual(item["sort_keys"]["arch"], "flux")
        self.assertNotIn("subarch", item["sort_keys"])

    def test_install_passes_subarch_to_a_page_registered_later(self):
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger, lambda path: "illustrious")
        page = FakePage()
        module.register_page(page)
        self.assertEqual(page.create_item("thing")["sort_keys"]["subarch"], "illustrious")

    def test_install_passes_subarch_to_a_page_already_present(self):
        module = FakeUiExtraNetworksModule()
        page = FakePage()
        module.extra_pages.append(page)
        patches.install_lora_arch_tagging(module, arch_for, self.logger, lambda path: "noobai")
        self.assertEqual(page.create_item("thing")["sort_keys"]["subarch"], "noobai")


class TestCheckpointsPageTagging(unittest.TestCase):
    """The Checkpoints tab's cards get the same tags as LoRA cards, so the
    browser can badge and filter them. The host registers that page before
    any extension's before_ui callback runs, so it is already in
    extra_pages when we install -- alongside, or without, the lora page."""

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_checkpoints_page_is_tagged(self):
        page = FakePage(name="checkpoints")
        self.assertTrue(patches.patch_lora_page([page], arch_for, self.logger, lambda path: "pony"))
        item = page.create_item("flux_thing")
        self.assertEqual(item["sort_keys"]["arch"], "flux")
        self.assertEqual(item["sort_keys"]["subarch"], "pony")

    def test_every_model_page_in_the_list_is_tagged(self):
        other = FakePage(name="textual inversion")
        checkpoints = FakePage(name="checkpoints")
        lora = FakePage(name="lora")
        self.assertTrue(patches.patch_lora_page([other, checkpoints, lora], arch_for, self.logger))
        self.assertIn("arch", checkpoints.create_item("a")["sort_keys"])
        self.assertIn("arch", lora.create_item("a")["sort_keys"])
        self.assertNotIn("arch", other.create_item("a")["sort_keys"])

    def test_install_tags_a_checkpoints_page_already_present(self):
        module = FakeUiExtraNetworksModule()
        checkpoints = FakePage(name="checkpoints")
        module.extra_pages.append(checkpoints)
        patches.install_lora_arch_tagging(module, arch_for, self.logger)
        self.assertEqual(checkpoints.create_item("thing")["sort_keys"]["arch"], "xl")

    def test_install_tags_a_checkpoints_page_registered_later(self):
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger)
        checkpoints = FakePage(name="checkpoints")
        module.register_page(checkpoints)
        self.assertEqual(checkpoints.create_item("thing")["sort_keys"]["arch"], "xl")

    def test_none_item_from_checkpoints_page_passes_through(self):
        # The host's checkpoints create_item returns None for an alias it
        # no longer knows.
        page = FakePage(name="checkpoints")
        page.create_item = lambda name, index=None, enable_filter=True: None
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "pony")
        self.assertIsNone(page.create_item("gone"))


class NewStyleCheckpointsPage(FakePage):
    """Host 2.34's checkpoints page: list_items builds its cards through a
    private helper and never calls create_item, so wrapping create_item
    alone leaves every card in the pane untagged."""

    def __init__(self):
        super().__init__(name="checkpoints")

    def create_item(self, name, index=None, enable_filter=True):
        return self._create_item(name, index)

    def _create_item(self, name, index):
        return {"name": name, "filename": f"/m/{name}.safetensors", "sort_keys": {"default": index}}

    def list_items(self):
        for index, name in enumerate(("flux_a", "b")):
            yield self._create_item(name, index)


class TestListItemsTagging(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_items_that_bypass_create_item_are_tagged(self):
        page = NewStyleCheckpointsPage()
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "sub")
        items = list(page.list_items())
        self.assertEqual([i["sort_keys"]["arch"] for i in items], ["flux", "xl"])
        self.assertEqual([i["sort_keys"]["subarch"] for i in items], ["sub", "sub"])
        # The single-card refresh still goes through create_item.
        self.assertEqual(page.create_item("flux_a")["sort_keys"]["arch"], "flux")

    def test_an_item_is_only_resolved_once(self):
        class Page(FakePage):
            def list_items(self):
                yield self.create_item("one")

        calls = []
        page = Page()
        patches.patch_lora_page([page], lambda path: calls.append(path) or "xl", self.logger)
        self.assertEqual(len(list(page.list_items())), 1)
        self.assertEqual(len(calls), 1)

    def test_detector_failure_still_lists_every_item(self):
        def boom(path):
            raise ValueError("detector broke")

        page = NewStyleCheckpointsPage()
        patches.patch_lora_page([page], boom, self.logger)
        self.assertEqual([i["name"] for i in page.list_items()], ["flux_a", "b"])


class TestSourceTagging(unittest.TestCase):
    """Where a sub-family came from travels with it, so the badge can
    mark a guess as a guess."""

    def setUp(self):
        self.logger = logging.getLogger("test-model-filter")
        self.logger.addHandler(logging.NullHandler())

    def test_source_is_tagged_next_to_the_subfamily(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "pony", lambda path: "filename")
        keys = page.create_item("thing")["sort_keys"]
        self.assertEqual((keys["subarch"], keys["subsrc"]), ("pony", "filename"))

    def test_no_source_without_a_subfamily(self):
        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "", lambda path: "filename")
        self.assertNotIn("subsrc", page.create_item("thing")["sort_keys"])

    def test_source_failure_keeps_the_other_tags(self):
        def boom(path):
            raise RuntimeError("state not ready")

        page = FakePage()
        patches.patch_lora_page([page], arch_for, self.logger, lambda path: "pony", boom)
        keys = page.create_item("thing")["sort_keys"]
        self.assertEqual((keys["arch"], keys["subarch"]), ("xl", "pony"))
        self.assertNotIn("subsrc", keys)

    def test_install_passes_the_source_through(self):
        module = FakeUiExtraNetworksModule()
        patches.install_lora_arch_tagging(module, arch_for, self.logger, lambda path: "pony", lambda path: "manual")
        page = FakePage()
        module.register_page(page)
        self.assertEqual(page.create_item("thing")["sort_keys"]["subsrc"], "manual")


if __name__ == "__main__":
    unittest.main()
