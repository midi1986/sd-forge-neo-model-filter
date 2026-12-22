import json
import os
import struct
import tempfile
import threading
import unittest

from lib_model_filter import scan, detect


def write_safetensors(path, header):
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)


XL_LORA = {"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0"},
           "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": {"shape": [4, 4]}}


class TestArchCache(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dir = self.temp_dir.name
        self.cache_path = os.path.join(self.dir, "arch_cache.json")
        self.model = os.path.join(self.dir, "a.safetensors")
        write_safetensors(self.model, XL_LORA)

    def test_put_then_get_round_trips(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.model, "xl")
        self.assertEqual(cache.get(self.model), "xl")

    def test_get_returns_none_for_unseen_file(self):
        self.assertIsNone(scan.ArchCache(self.cache_path).get(self.model))

    def test_snapshot_archs_returns_loaded_entries_with_no_revalidation(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.model, "xl")
        cache.save()

        reloaded = scan.ArchCache(self.cache_path)
        reloaded.load()
        # No get() call in between: snapshot_archs() must reflect what
        # load() put in memory without requiring a per-file get() (and
        # therefore without re-stat'ing the file), which is the whole
        # point of using it for a synchronous warm-start seed.
        self.assertEqual(reloaded.snapshot_archs(), {os.path.abspath(self.model): "xl"})

    def test_snapshot_archs_is_empty_for_an_unloaded_cache(self):
        self.assertEqual(scan.ArchCache(self.cache_path).snapshot_archs(), {})

    def test_survives_save_and_load(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.model, "xl")
        cache.save()
        reloaded = scan.ArchCache(self.cache_path)
        reloaded.load()
        self.assertEqual(reloaded.get(self.model), "xl")

    def test_entry_goes_stale_when_file_changes(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.model, "xl")
        with open(self.model, "ab") as f:
            f.write(b"padding-changes-size")
        self.assertIsNone(cache.get(self.model))

    def test_corrupt_cache_file_loads_as_empty(self):
        with open(self.cache_path, "w", encoding="utf-8") as f:
            f.write("{not json")
        cache = scan.ArchCache(self.cache_path)
        cache.load()
        self.assertIsNone(cache.get(self.model))

    def test_missing_file_is_not_cached(self):
        # NB: get() re-stats the file itself and returns None for a
        # missing file regardless of whether put() actually stored
        # anything for it -- so asserting only that get() is None here
        # does not prove put() skipped caching the ghost file; it only
        # proves get()'s own freshness check works (which it does even
        # when put() incorrectly cached a missing file with e.g. a
        # sentinel size/mtime). Inspect the cache's own entries directly
        # to actually catch that regression.
        cache = scan.ArchCache(self.cache_path)
        ghost = os.path.join(self.dir, "ghost.safetensors")
        cache.put(ghost, "xl")
        self.assertIsNone(cache.get(ghost))
        self.assertEqual(cache.snapshot_archs(), {})

    def test_concurrent_put_and_save_do_not_raise(self):
        cache = scan.ArchCache(self.cache_path)
        cache.put(self.model, "xl")

        # Create many model files to insert during concurrent saves
        extra_models = []
        for i in range(100):
            path = os.path.join(self.dir, f"extra_{i}.safetensors")
            write_safetensors(path, XL_LORA)
            extra_models.append(path)

        raised = []
        stop_event = threading.Event()
        model_idx = 0

        def concurrent_writer():
            # Continuously insert distinct new keys during saves
            nonlocal model_idx
            try:
                while not stop_event.is_set() and model_idx < len(extra_models):
                    cache.put(extra_models[model_idx], "xl")
                    model_idx += 1
                    # Continuous puts to maintain pressure
            except Exception as e:
                raised.append(e)

        def concurrent_save():
            try:
                # Run many saves to catch concurrent modifications
                for _ in range(500):
                    cache.save()
            except Exception as e:
                raised.append(e)

        # Start both threads
        writer = threading.Thread(target=concurrent_writer)
        saver = threading.Thread(target=concurrent_save)
        saver.start()
        writer.start()

        saver.join(timeout=20)
        stop_event.set()
        writer.join(timeout=20)

        self.assertEqual(len(raised), 0, f"Concurrent access raised: {raised}")


class TestScan(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dir = self.temp_dir.name
        self.cache_path = os.path.join(self.dir, "arch_cache.json")
        os.makedirs(os.path.join(self.dir, "nested"))
        write_safetensors(os.path.join(self.dir, "a.safetensors"), XL_LORA)
        write_safetensors(os.path.join(self.dir, "nested", "b.safetensors"), XL_LORA)
        with open(os.path.join(self.dir, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("ignore me")

    def test_iter_model_files_finds_safetensors_recursively(self):
        found = scan.iter_model_files([self.dir])
        self.assertEqual(len(found), 2)
        self.assertTrue(all(p.endswith(".safetensors") for p in found))

    def test_scan_classifies_every_file(self):
        result = scan.scan([self.dir], scan.ArchCache(self.cache_path))
        self.assertEqual(sorted(result.values()), ["xl", "xl"])

    def test_scan_persists_cache(self):
        scan.scan([self.dir], scan.ArchCache(self.cache_path))
        self.assertTrue(os.path.exists(self.cache_path))

    def test_scan_invokes_on_done(self):
        seen = {}
        scan.scan([self.dir], scan.ArchCache(self.cache_path), on_done=lambda r: seen.update(r))
        self.assertEqual(len(seen), 2)

    def test_raising_on_done_does_not_lose_cache(self):
        cache = scan.ArchCache(self.cache_path)

        def failing_callback(result):
            raise ValueError("callback failed")

        # scan should not raise and should still save cache
        result = scan.scan([self.dir], cache, on_done=failing_callback)
        self.assertEqual(len(result), 2)
        self.assertTrue(os.path.exists(self.cache_path))

        # reload and verify cache was persisted
        reloaded = scan.ArchCache(self.cache_path)
        reloaded.load()
        files = scan.iter_model_files([self.dir])
        for f in files:
            self.assertIsNotNone(reloaded.get(f))

    def test_background_scan_completes(self):
        # NB: thread.is_alive() being False after join() is ALSO true if
        # the scan thread crashed immediately with an unhandled exception
        # -- Python's threading.Thread swallows the exception (after
        # printing it) and the thread still terminates either way, so this
        # assertion alone can't tell "ran to completion" apart from "died
        # on the first line". Confirm the scan actually produced a result
        # via on_done, which is only reached after the whole scan runs.
        done = threading.Event()
        results = {}

        def on_done(result):
            results.update(result)
            done.set()

        thread = scan.start_background_scan([self.dir], scan.ArchCache(self.cache_path), on_done=on_done)
        thread.join(timeout=30)
        self.assertFalse(thread.is_alive())
        self.assertTrue(done.wait(timeout=5), "on_done was never called -- did the scan thread crash?")
        self.assertEqual(len(results), 2)

    def test_start_background_scan_delivers_on_done_with_full_result(self):
        # Regression test for a real incident: replacing start_background_scan
        # with a version that dropped on_done entirely left the whole test
        # suite green, because nothing exercised on_done through THIS entry
        # point specifically (test_scan_invokes_on_done covers scan()
        # directly, not the thread wrapper). Assert the callback is actually
        # invoked, with the complete result, via start_background_scan.
        done = threading.Event()
        captured = {}

        def on_done(result):
            captured.update(result)
            done.set()

        thread = scan.start_background_scan([self.dir], scan.ArchCache(self.cache_path), on_done=on_done)
        thread.join(timeout=30)
        self.assertTrue(done.wait(timeout=5), "on_done was never invoked by start_background_scan")
        expected = {os.path.abspath(p): "xl" for p in scan.iter_model_files([self.dir])}
        self.assertEqual(captured, expected)

    def test_scan_survives_an_unreadable_file(self):
        with open(os.path.join(self.dir, "broken.safetensors"), "wb") as f:
            f.write(b"\x01")
        result = scan.scan([self.dir], scan.ArchCache(self.cache_path))
        self.assertEqual(len(result), 3)

    def test_unknown_results_are_not_cached(self):
        # create a file that will be unclassifiable (unreadable)
        broken_path = os.path.join(self.dir, "broken.safetensors")
        with open(broken_path, "wb") as f:
            f.write(b"\x01")

        cache = scan.ArchCache(self.cache_path)
        result = scan.scan([self.dir], cache)

        # verify the result includes UNKNOWN
        self.assertEqual(result[os.path.abspath(broken_path)], detect.UNKNOWN)

        # verify it's NOT in the cache
        cache.load()
        self.assertIsNone(cache.get(broken_path))


if __name__ == "__main__":
    unittest.main()
