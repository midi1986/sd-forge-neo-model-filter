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
        f.write(b"\x00" * 16)


class TestReadHeader(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def test_reads_metadata_and_tensors(self):
        p = self.path("a.safetensors")
        write_safetensors(p, {"__metadata__": {"ss_base_model_version": "sdxl_base_v1-0"},
                              "model.diffusion_model.x.weight": {"dtype": "F16", "shape": [4, 8]}})
        header = detect.read_header(p)
        self.assertEqual(header["__metadata__"]["ss_base_model_version"], "sdxl_base_v1-0")
        self.assertEqual(header["model.diffusion_model.x.weight"]["shape"], [4, 8])

    def test_missing_file_returns_none(self):
        self.assertIsNone(detect.read_header(self.path("nope.safetensors")))

    def test_truncated_length_returns_none(self):
        p = self.path("short.safetensors")
        with open(p, "wb") as f:
            f.write(b"\x01\x02")
        self.assertIsNone(detect.read_header(p))

    def test_truncated_body_returns_none(self):
        p = self.path("cut.safetensors")
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", 500))
            f.write(b'{"a":')
        self.assertIsNone(detect.read_header(p))

    def test_oversized_header_returns_none(self):
        p = self.path("huge.safetensors")
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", detect.MAX_HEADER_BYTES + 1))
            f.write(b"{}")
        self.assertIsNone(detect.read_header(p))

    def test_invalid_json_returns_none(self):
        p = self.path("bad.safetensors")
        blob = b"not json at all"
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)
        self.assertIsNone(detect.read_header(p))

    def test_non_object_header_returns_none(self):
        p = self.path("list.safetensors")
        blob = b"[1, 2, 3]"
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)
        self.assertIsNone(detect.read_header(p))

    def test_pathologically_nested_json_returns_none_without_raising(self):
        # read_header's contract is that it never raises, for any header
        # content -- tools/scan_report.py calls it directly and relies on
        # that promise. json.loads raises RecursionError (not a
        # ValueError/JSONDecodeError) for deeply nested JSON, which the
        # original except (OSError, ValueError) clause did not catch.
        p = self.path("deeply_nested.safetensors")
        blob = (b"[" * 200000) + (b"]" * 200000)
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)
        self.assertIsNone(detect.read_header(p))


if __name__ == "__main__":
    unittest.main()
