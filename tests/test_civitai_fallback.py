"""Second-chance lookup by the header-less hash, and the Civitai details
kept for the card popup."""

import hashlib
import json
import os
import shutil
import struct
import tempfile
import unittest
from unittest import mock

from lib_model_filter import civitai


def safetensors_bytes(metadata: dict, data: bytes) -> bytes:
    header = json.dumps({"__metadata__": metadata}).encode()
    return struct.pack("<Q", len(header)) + header + data


class DataHash(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, name, content):
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def test_hashes_only_the_bytes_after_the_header(self):
        data = os.urandom(5000)
        path = self.write("a.safetensors", safetensors_bytes({"k": "v"}, data))
        self.assertEqual(civitai.data_sha256_file(path, chunk_size=1024), hashlib.sha256(data).hexdigest())

    def test_same_tensors_different_metadata_give_the_same_hash(self):
        data = os.urandom(300)
        a = self.write("a.safetensors", safetensors_bytes({"note": "original"}, data))
        b = self.write("b.safetensors", safetensors_bytes({"note": "edited locally, much longer"}, data))
        self.assertNotEqual(civitai.sha256_file(a), civitai.sha256_file(b))
        self.assertEqual(civitai.data_sha256_file(a), civitai.data_sha256_file(b))

    def test_not_a_safetensors_file(self):
        self.assertIsNone(civitai.data_sha256_file(self.write("short.safetensors", b"abc")))
        # A length prefix pointing past the end of the file.
        self.assertIsNone(civitai.data_sha256_file(self.write("lie.safetensors", struct.pack("<Q", 10**9) + b"xx")))
        self.assertIsNone(civitai.data_sha256_file(os.path.join(self.tmp, "missing.safetensors")))


class LookupDetails(unittest.TestCase):
    BODY = {
        "id": 77, "modelId": 12, "name": "v2.0", "baseModel": "Pony",
        "trainedWords": ["score_9", "  ", "my trigger", 5],
        "model": {"name": "My LoRA", "type": "LORA"},
    }

    def test_details_are_extracted(self):
        status, base_model, details = civitai.lookup_details("ab", lambda url: (200, json.dumps(self.BODY).encode()))
        self.assertEqual((status, base_model), ("found", "Pony"))
        self.assertEqual(details, {
            "model_id": 12, "version_id": 77, "model_name": "My LoRA", "version_name": "v2.0",
            "trained_words": ["score_9", "my trigger"],
        })

    def test_missing_fields_are_simply_absent(self):
        status, base_model, details = civitai.lookup_details("ab", lambda url: (200, b'{"baseModel": "Pony"}'))
        self.assertEqual((status, base_model, details), ("found", "Pony", {}))

    def test_wrongly_typed_fields_are_dropped(self):
        body = {"id": "x", "modelId": None, "name": 5, "baseModel": "Pony", "trainedWords": "nope", "model": []}
        self.assertEqual(civitai.lookup_details("ab", lambda url: (200, json.dumps(body).encode()))[2], {})

    def test_not_found_has_no_details(self):
        self.assertEqual(civitai.lookup_details("ab", lambda url: (404, b"")), ("not_found", None, {}))

    def test_a_200_that_is_not_a_model_version_is_not_an_answer(self):
        # A captive portal or proxy error page served as JSON with status
        # 200 must not be remembered as "Civitai does not know this file".
        for body in (b"{}", b'{"error": "login required"}'):
            with self.assertRaises(civitai.LookupUnavailable):
                civitai.lookup_details("ab", lambda url: (200, body))

    def test_lookup_keeps_its_two_value_shape(self):
        self.assertEqual(civitai.lookup("ab", lambda url: (200, json.dumps(self.BODY).encode())), ("found", "Pony"))


class JobCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache_path = os.path.join(self.tmp, "cache", "civitai_cache.json")
        self.cache = civitai.CivitaiCache(self.cache_path)
        self.urls = []

    def model(self, name, data=b"tensor bytes", metadata=None):
        path = os.path.join(self.tmp, name + ".safetensors")
        with open(path, "wb") as f:
            f.write(safetensors_bytes(metadata or {"n": name}, data + name.encode()))
        return path

    def fetch_from(self, responses):
        queue = list(responses)

        def fetch(url):
            self.urls.append(url)
            return queue.pop(0)

        return fetch

    def run_job(self, paths, responses, **kwargs):
        kwargs.setdefault("sleep", lambda seconds: None)
        return civitai.run_lookup(paths, self.cache, fetch=self.fetch_from(responses), **kwargs)

    @staticmethod
    def ok(base_model, **extra):
        return 200, json.dumps(dict({"id": 1, "modelId": 2, "baseModel": base_model}, **extra)).encode()


class DataHashFallback(JobCase):
    def test_found_by_data_hash_after_the_full_hash_misses(self):
        a = self.model("a")
        result = self.run_job([a], [(404, b""), self.ok("Illustrious")])
        self.assertEqual(self.urls, [civitai.API_URL + civitai.sha256_file(a), civitai.API_URL + civitai.data_sha256_file(a)])
        self.assertEqual(result, {os.path.abspath(a): "Illustrious"})
        self.assertEqual(self.cache.entry(a)["via"], "data")

    def test_found_by_full_hash_makes_one_request(self):
        a = self.model("a")
        self.run_job([a], [self.ok("Pony")])
        self.assertEqual(len(self.urls), 1)
        self.assertEqual(self.cache.entry(a)["via"], "sha256")

    def test_unknown_to_both_is_remembered_and_not_asked_again(self):
        a = self.model("a")
        self.run_job([a], [(404, b""), (404, b"")])
        entry = self.cache.entry(a)
        self.assertEqual((entry["status"], entry["data_checked"]), ("not_found", True))
        self.urls.clear()
        with mock.patch.object(civitai, "data_sha256_file") as hasher:
            self.run_job([a], [])
        self.assertEqual(self.urls, [])
        hasher.assert_not_called()

    def test_older_not_found_entry_gets_its_second_chance(self):
        """A cache written before this fallback existed: not_found, with a
        hash, never tried by data hash. One request, with the data hash."""
        a = self.model("a")
        self.cache.put_hash(a, civitai.sha256_file(a))
        self.cache.put_result(a, "not_found", None)
        result = self.run_job([a], [self.ok("NoobAI")])
        self.assertEqual(self.urls, [civitai.API_URL + civitai.data_sha256_file(a)])
        self.assertEqual(result, {os.path.abspath(a): "NoobAI"})

    def test_failed_second_request_is_retried_next_run(self):
        a = self.model("a")

        def fetch(url):
            self.urls.append(url)
            if len(self.urls) == 1:
                return 404, b""
            raise OSError("offline")

        civitai.run_lookup([a], self.cache, fetch=fetch, sleep=lambda s: None)
        entry = self.cache.entry(a)
        self.assertEqual(entry["status"], "not_found")
        self.assertNotIn("data_checked", entry)
        self.urls.clear()
        self.run_job([a], [self.ok("Pony")])
        self.assertEqual(self.urls, [civitai.API_URL + civitai.data_sha256_file(a)])

    def test_no_second_request_once_stopped(self):
        a = self.model("a")
        self.run_job([a], [(404, b"")], should_stop=lambda: len(self.urls) >= 1)
        self.assertEqual(len(self.urls), 1)

    def test_recheck_tries_both_hashes_again_without_rehashing(self):
        a = self.model("a")
        self.run_job([a], [(404, b""), (404, b"")])
        self.cache.clear_results()
        self.urls.clear()
        with mock.patch.object(civitai, "sha256_file") as full, mock.patch.object(civitai, "data_sha256_file") as data:
            self.run_job([a], [(404, b""), self.ok("Pony")])
        full.assert_not_called()
        data.assert_not_called()
        self.assertEqual(len(self.urls), 2)
        self.assertEqual(self.cache.entry(a)["base_model"], "Pony")


class Details(JobCase):
    def test_details_are_cached(self):
        a = self.model("a")
        self.run_job([a], [self.ok("Pony", name="v1", trainedWords=["trig"], model={"name": "Thing"})])
        self.assertEqual(self.cache.entry(a)["details"], {
            "model_id": 2, "version_id": 1, "model_name": "Thing", "version_name": "v1", "trained_words": ["trig"],
        })

    def test_older_found_entry_is_refreshed_once_for_its_details(self):
        a = self.model("a")
        self.cache.put_hash(a, civitai.sha256_file(a))
        self.cache.put_result(a, "found", "Pony")          # as an older version stored it
        self.run_job([a], [self.ok("Pony", model={"name": "Thing"})])
        self.assertEqual(self.urls, [civitai.API_URL + civitai.sha256_file(a)])
        self.assertEqual(self.cache.entry(a)["details"]["model_name"], "Thing")
        self.urls.clear()
        self.run_job([a], [])
        self.assertEqual(self.urls, [])

    def test_refresh_that_fails_keeps_the_old_answer(self):
        a = self.model("a")
        self.cache.put_hash(a, civitai.sha256_file(a))
        self.cache.put_result(a, "found", "Pony")
        result = self.run_job([a], [(500, b"")])
        self.assertEqual(result, {os.path.abspath(a): "Pony"})

    def test_sidecar_result_is_not_refreshed(self):
        a = self.model("a")
        with open(os.path.splitext(a)[0] + ".civitai.info", "w") as f:
            json.dump({"baseModel": "Pony"}, f)
        self.run_job([a], [])
        self.run_job([a], [])
        self.assertEqual(self.urls, [])

    def test_clear_results_drops_details_and_flags_but_keeps_both_hashes(self):
        a = self.model("a")
        self.run_job([a], [(404, b""), (404, b"")])
        self.cache.clear_results()
        entry = self.cache.entry(a)
        self.assertEqual(sorted(k for k in entry if k not in ("size", "mtime")), ["data_sha256", "sha256"])


if __name__ == "__main__":
    unittest.main()
