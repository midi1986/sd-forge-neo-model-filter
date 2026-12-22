"""Build trimmed header fixtures from the real model library.

Writes tests/fixtures/headers/*.json (tensor names + shapes only, no
weights, no metadata) plus a manifest of expected architectures taken
from tier 1 metadata.

Usage, from the repo root:
    <webui>/venv/Scripts/python.exe tools/make_fixtures.py <webui>/models/Lora <webui>/models/Stable-diffusion
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib_model_filter import detect  # noqa: E402

MAX_KEYS = 250
FIXTURE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures")


def iter_safetensors(roots):
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                if name.endswith(".safetensors"):
                    yield os.path.join(dirpath, name)


def trim(header):
    """Keep tensor names and shapes only; drop metadata and offsets."""
    out = {}
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if len(out) >= MAX_KEYS:
            break
        shape = value.get("shape") if isinstance(value, dict) else None
        out[key] = {"shape": shape}
    return out


def main(roots):
    headers_dir = os.path.join(FIXTURE_DIR, "headers")
    os.makedirs(headers_dir, exist_ok=True)
    manifest = {}
    seen = set()

    for path in iter_safetensors(roots):
        header = detect.read_header(path)
        if header is None:
            continue
        expected = detect.arch_from_metadata(header.get("__metadata__") or {})
        if expected is None:
            continue
        trimmed = trim(header)
        signature = (expected, tuple(sorted(trimmed))[:40])
        if signature in seen:
            continue
        seen.add(signature)

        name = f"{expected}_{len(manifest):03d}.json"
        with open(os.path.join(headers_dir, name), "w", encoding="utf-8") as f:
            json.dump(trimmed, f, indent=1, sort_keys=True)
        manifest[name] = expected

    with open(os.path.join(FIXTURE_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    print(f"wrote {len(manifest)} fixtures to {headers_dir}")
    counts = {}
    for arch in manifest.values():
        counts[arch] = counts.get(arch, 0) + 1
    for arch, count in sorted(counts.items()):
        print(f"  {arch:8s} {count}")


if __name__ == "__main__":
    main(sys.argv[1:])
