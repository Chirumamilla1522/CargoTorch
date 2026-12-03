"""Inventory every tracked path and pinned submodule in the PyTorch rewrite."""

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess

PYTORCH_REVISION = "0fabc3ba44823f257e70ce397d989c8de5e362c1"
MAPPED = {
    "aten/src/ATen/native/Embedding.cpp": (
        "src/tensor.rs;src/tensor/indexing.rs", "Dense embedding lookup and backward",
    ),
    "aten/src/ATen/native/TensorAdvancedIndexing.cpp": (
        "src/tensor/indexing.rs", "Gather and scalar masked fill on CPU F32",
    ),
    "aten/src/ATen/native/cpu/ScatterGatherKernel.cpp": (
        "src/tensor/indexing.rs", "Gather with dense backward on contiguous tensors",
    ),
    "aten/src/ATen/native/cpu/IndexKernel.cpp": (
        "src/tensor/indexing.rs", "Boolean masks with scalar fill on contiguous tensors",
    ),
    "aten/src/ATen/native/native_functions.yaml": (
        "scripts/operator_coverage.py", "Native overload coverage derived from the pinned schemas",
    ),
}


def paths(checkout, revision, prefix=""):
    tree = subprocess.check_output(["git", "-C", checkout, "ls-tree", "-rz", revision])
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        metadata, filename = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode("ascii").split()
        filename = os.fsdecode(filename)
        path = f"{prefix}/{filename}" if prefix else filename
        owner = prefix or "pytorch"
        yield path, owner, revision, oid, mode
        if kind == "commit":
            submodule = checkout / filename
            if not (submodule / ".git").is_file():
                raise ValueError(f"Initialize the pinned submodule at {path} before inventorying it")
            yield from paths(submodule, oid, path)


def write_inventory(project, upstream, output):
    for rust, _ in MAPPED.values():
        for path in rust.split(";"):
            if not (project / path).is_file():
                raise ValueError(f"Missing rewrite implementation {path}")

    counts = Counter()
    found_mappings = set()
    for path, owner, revision, oid, mode in paths(upstream, PYTORCH_REVISION):
        state, rewrite, note = "pending", "", ""
        if path in MAPPED:
            state = "partial"
            rewrite, note = MAPPED[path]
            found_mappings.add(path)
        elif mode == "160000":
            state = "submodule_reference"
            note = "Pinned dependency. Contents are recorded as individual rows."
        counts[state] += 1
        if output is not None:
            output.writerow((path, owner, revision, oid, mode, state, rewrite, note))

    missing = MAPPED.keys() - found_mappings
    if missing:
        raise ValueError(f"Rewrite mappings missing from upstream: {sorted(missing)}")
    return counts


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=project / "upstream" / "pytorch")
    parser.add_argument("--csv", type=Path, help="write all entries and rewrite status to a CSV")
    args = parser.parse_args()

    if args.csv is None:
        counts = write_inventory(project, args.upstream, None)
    else:
        with args.csv.open("w", newline="", encoding="utf-8", errors="backslashreplace") as file:
            writer = csv.writer(file)
            writer.writerow(
                ("path", "checkout", "commit", "object", "mode", "status", "implementation", "notes")
            )
            counts = write_inventory(project, args.upstream, writer)
    print(
        f"PyTorch {PYTORCH_REVISION[:12]}: {sum(counts.values()):,} tracked entries including "
        f"{counts['submodule_reference']} submodule links. "
        f"{counts['partial']} partial mappings; {counts['pending']:,} pending file reviews."
    )


if __name__ == "__main__":
    main()
