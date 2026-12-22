"""Classify the whole model library and report coverage.

Usage, from the repo root:
    <webui>/venv/Scripts/python.exe tools/scan_report.py <webui>/models/Lora <webui>/models/Stable-diffusion
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib_model_filter import detect  # noqa: E402


def main(roots):
    files = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                if name.endswith(".safetensors"):
                    files.append(os.path.join(dirpath, name))

    started = time.time()
    counts, disagreements, unknowns = {}, [], []
    unresolved = 0

    for path in files:
        header = detect.read_header(path)
        if header is None:
            unknowns.append(path)
            counts[detect.UNKNOWN] = counts.get(detect.UNKNOWN, 0) + 1
            continue

        declared = detect.arch_from_metadata(header.get("__metadata__") or {})
        structural = detect.arch_from_keys(header)
        # This is the same ladder the extension actually uses (declared wins
        # unless a definitional tensor marker proves otherwise), NOT the
        # pre-override "declared or structural or UNKNOWN" ladder -- using
        # that here would make the per-architecture counts below disagree
        # with what the extension itself shows, and would make "unresolved"
        # below meaningless.
        arch = detect.detect_arch(path)
        counts[arch] = counts.get(arch, 0) + 1

        if declared and structural and declared != structural:
            # The override (detect.detect_arch) may have already resolved
            # this disagreement in favour of the tensors. "Unresolved" means
            # the declaration still won despite contradicting structure --
            # the real trainer-defect case this tool exists to catch.
            resolved = arch != declared
            if not resolved:
                unresolved += 1
            status = "resolved" if resolved else "UNRESOLVED"
            disagreements.append(
                f"{os.path.basename(path)}: metadata={declared} keys={structural} -> {arch} ({status})"
            )

        if arch == detect.UNKNOWN:
            unknowns.append(path)

    total = len(files)
    known = total - counts.get(detect.UNKNOWN, 0)
    print(f"scanned {total} files in {time.time() - started:.1f}s")
    print(f"classified {known}/{total} ({100.0 * known / max(total, 1):.1f}%)\n")
    for arch, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {arch:8s} {count}")

    print(f"\ntier disagreements: {len(disagreements)} (unresolved: {unresolved})")
    for line in disagreements:
        print("  " + line)

    print(f"\nunknown: {len(unknowns)}")
    for path in unknowns:
        print("  " + os.path.basename(path))


if __name__ == "__main__":
    main(sys.argv[1:])
