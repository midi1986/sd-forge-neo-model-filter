import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

from lib_model_filter import civitai


class Crash(BaseException):
    """Stands in for the process dying mid-run: not an Exception, so
    nothing inside run_lookup is allowed to swallow it."""


class JobCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache_path = os.path.join(self.tmp, "cache", "civitai_cache.json")
        self.cache = civitai.CivitaiCache(self.cache_path)
        self.sleeps = []
        self.urls = []

    def model(self, name, data=None):
        path = os.path.join(self.tmp, "models", name + ".safetensors")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data if data is not None else name.encode())
        return path

    def models(self, count):
        return [self.model("m%02d" % i) for i in range(count)]

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def fetch_from(self, responses):
        """A fetch that plays back ``responses`` in order. Each item is a
        (status, body) pair, an exception instance to raise, or a callable
        taking the url."""
        queue = list(responses)

        def fetch(url):
            self.urls.append(url)
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            if callable(item):
                return item(url)
            return item

        return fetch

    def run_job(self, paths, fetch, **kwargs):
        kwargs.setdefault("sleep", self.sleep)
        return civitai.run_lookup(paths, self.cache, fetch=fetch, **kwargs)

    @staticmethod
    def ok(base_model):
        return 200, json.dumps({"baseModel": base_model}).encode()

    def statuses_on_disk(self):
        fresh = civitai.CivitaiCache(self.cache_path)
        fresh.load()
        return [e for e in fresh._entries.values() if "status" in e]


class RunLookup(JobCase):
    def test_found_and_not_found_are_cached_and_returned(self):
        a, b = self.model("a"), self.model("b")
        result = self.run_job([a, b], self.fetch_from([self.ok("Pony"), (404, b"")]))
        self.assertEqual(result, {os.path.abspath(a): "Pony"})
        self.assertEqual(self.cache.entry(a)["status"], "found")
        self.assertEqual(self.cache.entry(b)["status"], "not_found")

    def test_request_uses_the_files_real_hash(self):
        a = self.model("a", b"some bytes")
        self.run_job([a], self.fetch_from([(404, b"")]))
        self.assertEqual(self.urls, [civitai.API_URL + civitai.sha256_file(a)])

    def test_second_run_makes_no_requests_and_no_hashing(self):
        paths = [self.model("a"), self.model("b")]
        self.run_job(paths, self.fetch_from([self.ok("Pony"), (404, b"")]))
        self.urls.clear()

        known = mock.Mock(return_value=None)
        with mock.patch.object(civitai, "sha256_file") as hasher:
            result = self.run_job(paths, self.fetch_from([]), known_hash=known)
        self.assertEqual(self.urls, [])
        hasher.assert_not_called()
        known.assert_not_called()
        self.assertEqual(result, {os.path.abspath(paths[0]): "Pony"})

    def test_sidecar_skips_hash_and_request(self):
        a = self.model("a")
        with open(os.path.splitext(a)[0] + ".civitai.info", "w") as f:
            json.dump({"baseModel": "Illustrious"}, f)
        with mock.patch.object(civitai, "sha256_file") as hasher:
            result = self.run_job([a], self.fetch_from([]))
        hasher.assert_not_called()
        self.assertEqual(self.urls, [])
        self.assertEqual(result, {os.path.abspath(a): "Illustrious"})

    def test_known_hash_is_used_instead_of_hashing(self):
        a = self.model("a")
        seen = []

        def known(path):
            seen.append(path)
            return "feed"

        with mock.patch.object(civitai, "sha256_file") as hasher:
            self.run_job([a], self.fetch_from([(404, b"")]), known_hash=known)
        hasher.assert_not_called()
        self.assertEqual(seen, [a])
        self.assertEqual(self.urls, [civitai.API_URL + "feed"])
        self.assertEqual(self.cache.entry(a)["sha256"], "feed")

    def test_known_hash_failure_falls_back_to_hashing(self):
        a = self.model("a")

        def known(path):
            raise RuntimeError("host cache unavailable")

        self.run_job([a], self.fetch_from([(404, b"")]), known_hash=known)
        self.assertEqual(self.urls, [civitai.API_URL + civitai.sha256_file(a)])

    def test_cached_hash_is_reused_after_clear_results(self):
        a = self.model("a")
        self.run_job([a], self.fetch_from([(404, b"")]))
        self.cache.clear_results()
        self.urls.clear()
        with mock.patch.object(civitai, "sha256_file") as hasher:
            result = self.run_job([a], self.fetch_from([self.ok("NoobAI")]))
        hasher.assert_not_called()
        self.assertEqual(len(self.urls), 1)
        self.assertEqual(result, {os.path.abspath(a): "NoobAI"})

    def test_network_failure_is_not_cached_and_job_stops_after_five(self):
        paths = self.models(8)
        done = []
        self.run_job(
            paths, self.fetch_from([OSError("offline")] * 8),
            on_done=lambda result, completed: done.append((result, completed)),
        )
        self.assertEqual(len(self.urls), 5)
        for path in paths:
            entry = self.cache.entry(path)
            self.assertTrue(entry is None or "status" not in entry, path)
        self.assertEqual(done, [({}, False)])
        self.assertEqual(self.statuses_on_disk(), [])

    def test_success_resets_failure_counter(self):
        paths = self.models(10)
        down = OSError("offline")
        pattern = [down] * 4 + [(404, b"")] + [down] * 4 + [(404, b"")]
        done = []
        self.run_job(paths, self.fetch_from(pattern), on_done=lambda r, c: done.append(c))
        self.assertEqual(len(self.urls), 10)
        self.assertEqual(done, [True])

    def test_rate_limit_waits_then_retries_same_file(self):
        a = self.model("a")
        result = self.run_job([a], self.fetch_from([(429, b""), self.ok("Pony")]))
        self.assertEqual(self.urls, [self.urls[0], self.urls[0]])
        self.assertIn(60.0, self.sleeps)
        self.assertEqual(result, {os.path.abspath(a): "Pony"})

    def test_deleted_file_is_skipped(self):
        a, c = self.model("a"), self.model("c")
        gone = os.path.join(self.tmp, "models", "gone.safetensors")
        done = []
        result = self.run_job(
            [a, gone, c], self.fetch_from([self.ok("Pony"), self.ok("Illustrious")]),
            on_done=lambda r, completed: done.append(completed),
        )
        self.assertEqual(result, {os.path.abspath(a): "Pony", os.path.abspath(c): "Illustrious"})
        self.assertEqual(done, [True])

    def test_file_replaced_during_lookup_stores_nothing(self):
        a = self.model("a", b"original")

        def replace_then_answer(url):
            with open(a, "wb") as f:
                f.write(b"a replacement of a different length")
            return self.ok("Pony")

        result = self.run_job([a], self.fetch_from([replace_then_answer]))
        self.assertIsNone(self.cache.entry(a))
        self.assertEqual(result, {})

    def test_progress_saves_survive_interruption(self):
        paths = self.models(30)
        responses = [(404, b"")] * 26 + [Crash()]
        with self.assertRaises(Crash):
            self.run_job(paths, self.fetch_from(responses))
        self.assertEqual(len(self.statuses_on_disk()), 25)

    def test_should_stop_ends_early_with_completed_false(self):
        paths = self.models(6)
        done = []
        self.run_job(
            paths, self.fetch_from([(404, b"")] * 6),
            should_stop=lambda: len(self.urls) >= 2,
            on_done=lambda r, completed: done.append(completed),
        )
        self.assertEqual(len(self.urls), 2)
        self.assertEqual(done, [False])
        self.assertEqual(len(self.statuses_on_disk()), 2)

    def test_throttle_sleeps_only_after_requests(self):
        a, b, c = self.model("a"), self.model("b"), self.model("c")
        with open(os.path.splitext(b)[0] + ".civitai.info", "w") as f:
            json.dump({"baseModel": "Pony"}, f)
        self.run_job([a, b, c], self.fetch_from([(404, b""), (404, b"")]))
        self.assertEqual(self.sleeps, [1.0, 1.0])

    def test_progress_reports_every_file(self):
        paths = self.models(3)
        seen = []
        self.run_job(paths, self.fetch_from([(404, b"")] * 3), on_progress=lambda d, t: seen.append((d, t)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])

    def test_raising_callbacks_do_not_break_the_job(self):
        paths = self.models(2)

        def boom(*args):
            raise RuntimeError("callback bug")

        result = self.run_job(paths, self.fetch_from([self.ok("Pony"), (404, b"")]), on_progress=boom, on_done=boom)
        self.assertEqual(result, {os.path.abspath(paths[0]): "Pony"})


class Runner(JobCase):
    def test_runner_refuses_second_start_while_running(self):
        paths = self.models(2)
        entered, release = threading.Event(), threading.Event()

        def blocking(url):
            entered.set()
            release.wait(5)
            return 404, b""

        runner = civitai.LookupRunner()
        self.assertTrue(runner.start(paths, self.cache, fetch=blocking, sleep=self.sleep))
        self.assertTrue(entered.wait(5))
        self.assertTrue(runner.running)
        self.assertFalse(runner.start(paths, self.cache, fetch=blocking, sleep=self.sleep))
        release.set()
        runner.join(5)
        self.assertFalse(runner.running)

    def test_stop_ends_the_job_early(self):
        paths = self.models(5)
        entered, release = threading.Event(), threading.Event()
        calls, done = [], []

        def blocking(url):
            calls.append(url)
            entered.set()
            release.wait(5)
            return 404, b""

        runner = civitai.LookupRunner()
        runner.start(paths, self.cache, fetch=blocking, sleep=self.sleep,
                     on_done=lambda r, completed: done.append(completed))
        self.assertTrue(entered.wait(5))
        runner.stop()
        release.set()
        runner.join(5)
        self.assertEqual(len(calls), 1)
        self.assertEqual(done, [False])

    def test_runner_can_start_again_after_finishing(self):
        paths = self.models(1)
        runner = civitai.LookupRunner()
        self.assertTrue(runner.start(paths, self.cache, fetch=lambda url: (404, b""), sleep=self.sleep))
        runner.join(5)
        self.cache.clear_results()
        self.assertTrue(runner.start(paths, self.cache, fetch=lambda url: (404, b""), sleep=self.sleep))
        runner.join(5)


class ReviewFixes(JobCase):
    def test_file_replaced_while_hashing_leaves_no_stale_hash(self):
        """A downloader finishing mid-hash: the hash is of bytes that are
        gone. It must not be stored under the new file, or the next run
        would reuse it and cache Civitai's answer about the old bytes."""
        a = self.model("a", b"old bytes")
        real_hash = civitai.sha256_file

        def hash_then_replace(path, **kwargs):
            digest = real_hash(path, **kwargs)
            with open(path, "wb") as f:
                f.write(b"new bytes, of a different length")
            return digest

        with mock.patch.object(civitai, "sha256_file", side_effect=hash_then_replace):
            self.run_job([a], self.fetch_from([self.ok("Pony")]))
        self.assertIsNone(self.cache.entry(a))

        self.urls.clear()
        result = self.run_job([a], self.fetch_from([self.ok("Illustrious")]))
        self.assertEqual(self.urls, [civitai.API_URL + real_hash(a)])
        self.assertEqual(result, {os.path.abspath(a): "Illustrious"})

    def test_no_request_is_sent_once_stopped_during_hashing(self):
        """Switching the setting off while a large file is being hashed
        must not still send that file's hash."""
        a, b = self.model("a"), self.model("b")
        stopped = []

        def known(path):
            stopped.append(True)      # "the user turned it off meanwhile"
            return "feed"

        done = []
        self.run_job(
            [a, b], self.fetch_from([]), known_hash=known,
            should_stop=lambda: bool(stopped),
            on_done=lambda r, completed: done.append(completed),
        )
        self.assertEqual(self.urls, [])
        self.assertEqual(done, [False])
        # The hash itself is kept: it is local work, not a disclosure.
        self.assertEqual(self.cache.entry(a)["sha256"], "feed")

    def test_results_are_saved_on_a_time_interval_too(self):
        paths = self.models(3)
        now = [0.0]

        def clock():
            now[0] += 40.0
            return now[0]

        with self.assertRaises(Crash):
            self.run_job(paths, self.fetch_from([(404, b""), (404, b""), Crash()]), clock=clock)
        self.assertEqual(len(self.statuses_on_disk()), 2)

    def test_a_bare_hash_is_saved_on_the_time_interval(self):
        """Hashing is the expensive part. A hash whose request failed has
        no result to count towards SAVE_EVERY, and must still reach disk."""
        a, b = self.model("a"), self.model("b")
        now = [0.0]

        def clock():
            now[0] += 40.0
            return now[0]

        with self.assertRaises(Crash):
            self.run_job([a, b], self.fetch_from([OSError("offline"), Crash()]), clock=clock)
        fresh = civitai.CivitaiCache(self.cache_path)
        fresh.load()
        self.assertEqual(fresh.entry(a)["sha256"], civitai.sha256_file(a))

    def test_no_time_based_save_before_the_interval(self):
        paths = self.models(3)
        with self.assertRaises(Crash):
            self.run_job(paths, self.fetch_from([(404, b""), (404, b""), Crash()]), clock=lambda: 5.0)
        self.assertEqual(self.statuses_on_disk(), [])


if __name__ == "__main__":
    unittest.main()
