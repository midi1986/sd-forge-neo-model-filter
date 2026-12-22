import hashlib
import json
import os
import shutil
import tempfile
import unittest

from lib_model_filter import civitai


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, relative, data=b"x"):
        path = os.path.join(self.tmp, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path


class Sha256File(TempDirCase):
    def test_matches_hashlib_across_chunk_boundary(self):
        data = os.urandom(3 * 1024 + 17)
        path = self.write("a.safetensors", data)
        self.assertEqual(
            civitai.sha256_file(path, chunk_size=1024),
            hashlib.sha256(data).hexdigest(),
        )

    def test_missing_file(self):
        self.assertIsNone(civitai.sha256_file(os.path.join(self.tmp, "nope.safetensors")))


class Sidecar(TempDirCase):
    def setUp(self):
        super().setUp()
        self.model = self.write("sub/My Lora.safetensors")
        self.sidecar = os.path.join(self.tmp, "sub", "My Lora.civitai.info")

    def put(self, text):
        with open(self.sidecar, "w", encoding="utf-8") as f:
            f.write(text)

    def test_reads_base_model(self):
        self.put(json.dumps({"id": 1, "baseModel": "Pony"}))
        self.assertEqual(civitai.sidecar_base_model(self.model), "Pony")

    def test_missing_sidecar(self):
        self.assertIsNone(civitai.sidecar_base_model(self.model))

    def test_malformed_or_wrong_type(self):
        for text in ("not json", json.dumps({"baseModel": 5}), json.dumps([1, 2]), json.dumps({"baseModel": "  "})):
            self.put(text)
            self.assertIsNone(civitai.sidecar_base_model(self.model), text)


class Lookup(unittest.TestCase):
    def test_found(self):
        fetch = lambda url: (200, b'{"baseModel": "Illustrious"}')
        self.assertEqual(civitai.lookup("ab12", fetch), ("found", "Illustrious"))

    def test_url_is_api_plus_hash(self):
        seen = []

        def fetch(url):
            seen.append(url)
            return 404, b""

        civitai.lookup("ab12", fetch)
        self.assertEqual(seen, [civitai.API_URL + "ab12"])
        self.assertEqual(civitai.API_URL, "https://civitai.com/api/v1/model-versions/by-hash/")

    def test_404_is_not_found(self):
        self.assertEqual(civitai.lookup("ab12", lambda url: (404, b"")), ("not_found", None))

    def test_200_without_base_model_is_not_found(self):
        self.assertEqual(civitai.lookup("ab12", lambda url: (200, b'{"id": 1}')), ("not_found", None))

    def test_429_raises_rate_limited(self):
        with self.assertRaises(civitai.LookupUnavailable) as ctx:
            civitai.lookup("ab12", lambda url: (429, b""))
        self.assertTrue(ctx.exception.rate_limited)

    def test_500_bad_json_and_fetch_error_raise_unavailable(self):
        def raising(url):
            raise OSError("no network")

        for fetch in (lambda url: (500, b""), lambda url: (200, b"<html>"), raising):
            with self.assertRaises(civitai.LookupUnavailable) as ctx:
                civitai.lookup("ab12", fetch)
            self.assertFalse(ctx.exception.rate_limited)


class Cache(TempDirCase):
    def setUp(self):
        super().setUp()
        self.cache_path = os.path.join(self.tmp, "cache", "civitai_cache.json")
        self.cache = civitai.CivitaiCache(self.cache_path)
        self.model = self.write("m/one.safetensors", b"12345")

    def test_round_trip(self):
        self.cache.put_hash(self.model, "feed")
        self.cache.put_result(self.model, "found", "Pony")
        self.cache.save()

        fresh = civitai.CivitaiCache(self.cache_path)
        fresh.load()
        size, mtime = fresh.stat_of(self.model)
        self.assertEqual(
            fresh.entry(self.model),
            {"sha256": "feed", "status": "found", "base_model": "Pony", "size": size, "mtime": mtime},
        )

    def test_entry_invalidated_when_file_changes(self):
        self.cache.put_hash(self.model, "feed")
        self.assertIsNotNone(self.cache.entry(self.model))
        self.write("m/one.safetensors", b"a different length")
        self.assertIsNone(self.cache.entry(self.model))

    def test_put_result_rejected_when_stat_differs(self):
        before = self.cache.stat_of(self.model)
        self.write("m/one.safetensors", b"a different length")
        self.cache.put_result(self.model, "found", "Pony", stat=before)
        self.assertIsNone(self.cache.entry(self.model))

    def test_put_result_without_hash_is_allowed(self):
        self.cache.put_result(self.model, "found", "Illustrious")
        self.assertEqual(self.cache.entry(self.model)["base_model"], "Illustrious")
        self.assertNotIn("sha256", self.cache.entry(self.model))

    def test_clear_results_keeps_hashes(self):
        self.cache.put_hash(self.model, "feed")
        self.cache.put_result(self.model, "not_found", None)
        self.cache.clear_results()
        entry = self.cache.entry(self.model)
        self.assertEqual(entry["sha256"], "feed")
        self.assertNotIn("status", entry)
        self.assertNotIn("base_model", entry)

    def test_snapshot_only_found(self):
        other = self.write("m/two.safetensors", b"678")
        self.cache.put_result(self.model, "found", "Pony")
        self.cache.put_result(other, "not_found", None)
        self.assertEqual(self.cache.snapshot_base_models(), {os.path.abspath(self.model): "Pony"})

    def test_corrupt_file_loads_empty(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w") as f:
            f.write("{{{")
        self.cache.load()
        self.assertIsNone(self.cache.entry(self.model))

    def test_missing_file_stores_nothing(self):
        gone = os.path.join(self.tmp, "m", "gone.safetensors")
        self.cache.put_hash(gone, "feed")
        self.cache.put_result(gone, "found", "Pony")
        self.assertIsNone(self.cache.entry(gone))
        self.assertEqual(self.cache.snapshot_base_models(), {})


class SharedCache(TempDirCase):
    """The host re-executes scripts/model_filter.py on a UI reload while a
    lookup job from before the reload may still be running. Both must end
    up holding the same cache object, or the old job's final save would
    overwrite whatever the new one wrote."""

    def setUp(self):
        super().setUp()
        self.addCleanup(civitai._SHARED_CACHES.clear)
        self.cache_path = os.path.join(self.tmp, "cache", "civitai_cache.json")
        self.model = self.write("m/one.safetensors", b"12345")

    def test_same_path_returns_the_same_instance(self):
        first = civitai.shared_cache(self.cache_path)
        self.assertIs(civitai.shared_cache(os.path.join(self.tmp, "cache", ".", "civitai_cache.json")), first)

    def test_loaded_from_disk_on_first_use_only(self):
        seed = civitai.CivitaiCache(self.cache_path)
        seed.put_result(self.model, "found", "Pony")
        seed.save()

        shared = civitai.shared_cache(self.cache_path)
        self.assertEqual(shared.entry(self.model)["base_model"], "Pony")

        shared.put_result(self.model, "found", "Illustrious")   # not saved
        again = civitai.shared_cache(self.cache_path)
        self.assertEqual(again.entry(self.model)["base_model"], "Illustrious")

    def test_module_runner_singleton_exists(self):
        self.assertIsInstance(civitai.RUNNER, civitai.LookupRunner)


class PutHashGuard(TempDirCase):
    def test_put_hash_rejected_when_stat_differs(self):
        cache = civitai.CivitaiCache(os.path.join(self.tmp, "cache", "c.json"))
        model = self.write("m/one.safetensors", b"12345")
        before = cache.stat_of(model)
        self.write("m/one.safetensors", b"a different length")
        cache.put_hash(model, "feed", stat=before)
        self.assertIsNone(cache.entry(model))


if __name__ == "__main__":
    unittest.main()
