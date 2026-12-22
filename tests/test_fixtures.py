import json
import os
import unittest

from lib_model_filter import detect

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load_manifest():
    with open(os.path.join(FIXTURE_DIR, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def load_fixture(name):
    with open(os.path.join(FIXTURE_DIR, "headers", name), encoding="utf-8") as f:
        return json.load(f)


class TestFixtureCorpus(unittest.TestCase):
    def test_manifest_is_not_empty(self):
        self.assertGreater(len(load_manifest()), 0)

    def test_every_fixture_file_exists_and_parses(self):
        for name in load_manifest():
            header = load_fixture(name)
            self.assertIsInstance(header, dict)
            self.assertGreater(len(header), 0, name)

    def test_every_label_is_a_known_arch(self):
        for name, arch in load_manifest().items():
            self.assertIn(arch, detect.ARCHS, name)

    def test_fixtures_carry_no_metadata(self):
        for name in load_manifest():
            self.assertNotIn("__metadata__", load_fixture(name), name)

    def test_every_expected_architecture_is_represented(self):
        # A future regeneration of this corpus (tools/make_fixtures.py)
        # could silently drop an entire architecture class -- e.g. if the
        # sampled library subset changed, or a quarantine (see
        # tests/fixtures/README.md) removed the last fixture of one arch --
        # and every other test here would stay green, since they all
        # iterate *whatever* the manifest happens to contain. Pin the
        # architectures this corpus is known to cover today so that kind
        # of silent narrowing fails loudly instead.
        present = set(load_manifest().values())
        for arch in ("xl", "flux", "sd", "anima"):
            self.assertIn(arch, present, f"expected fixture architecture {arch!r} missing from manifest")


if __name__ == "__main__":
    unittest.main()
