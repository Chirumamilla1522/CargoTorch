"""Inventory every tracked path and pinned submodule in the PyTorch rewrite."""

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess

PYTORCH_REVISION = "0fabc3ba44823f257e70ce397d989c8de5e362c1"
MAPPED = {
    "aten/src/ATen/AccumulateType.h": (
        "src/tensor/typed/scan.rs", "Widened CPU accumulation for integral, real, and complex scans",
    ),
    "aten/src/ATen/EmptyTensor.cpp": (
        "src/tensor/typed.rs;src/tensor/layout.rs", "Concrete dense and strided CPU and Meta allocation",
    ),
    "aten/src/ATen/ConjugateFallback.cpp": (
        "src/tensor.rs;src/tensor/layout.rs;src/tensor/inplace.rs",
        "Reads and writes through lazy conjugate views for the mapped CPU kernels",
    ),
    "aten/src/ATen/ExpandUtils.cpp": (
        "src/tensor/layout.rs", "Zero-stride expansion and dense output stride inference",
    ),
    "aten/src/ATen/InferSize.h": (
        "src/tensor/layout.rs", "Concrete shape inference with one unknown dimension",
    ),
    "aten/src/ATen/MemoryOverlap.cpp": (
        "src/tensor/inplace.rs;src/tensor/layout.rs;src/tensor/typed/advanced_index.rs",
        "Overlap checks for in-place CPU pointwise operations and indexed writes",
    ),
    "aten/src/ATen/OpMathType.h": (
        "src/dtype.rs;src/dtype/half.rs", "F32 arithmetic and accumulation for CPU F16 and BF16 values",
    ),
    "aten/src/ATen/TensorIterator.cpp": (
        "src/tensor/typed.rs;src/tensor/layout.rs",
        "Broadcast metadata, scalar CPU operands, and dense CPU and Meta output stride order",
    ),
    "aten/src/ATen/TensorUtils.cpp": (
        "src/tensor/layout.rs", "Stride inference for shape views",
    ),
    "aten/src/ATen/native/Copy.cpp": (
        "src/tensor/inplace.rs", "In-place copying with same-dtype CPU F32 broadcasting",
    ),
    "aten/src/ATen/native/ComplexHelper.h": (
        "src/tensor/complex.rs;src/tensor/storage.rs;src/tensor/layout.rs",
        "Shared complex and real reinterpretation views with offset and stride validation",
    ),
    "aten/src/ATen/native/Embedding.cpp": (
        "src/tensor.rs;src/tensor/indexing.rs", "Dense embedding lookup and backward",
    ),
    "aten/src/ATen/native/Fill.cpp": (
        "src/tensor/inplace.rs;src/tensor/meta.rs", "In-place scalar fills on strided CPU and Meta tensors",
    ),
    "aten/src/ATen/native/LinearAlgebra.cpp": (
        "src/tensor/matmul.rs;src/tensor/meta.rs;src/tensor/typed/blas.rs",
        "Strided, batched, affine, outer, and integer matrix products, plus Meta shape and dtype inference",
    ),
    "aten/src/ATen/native/Blas.cpp": (
        "src/tensor/matmul.rs;src/tensor/typed/blas.rs",
        "Vector dot and conjugating dot products, matrix-vector products, and scaled bias",
    ),
    "aten/src/ATen/native/Linear.cpp": (
        "src/tensor/typed/blas.rs", "Contraction over explicit axes and broadcasting of size-one contracted dimensions",
    ),
    "aten/src/ATen/native/Pow.cpp": (
        "src/tensor/typed/power.rs", "Power overloads, wrapped scalars, in-place casting, and F64 or C128 float_power",
    ),
    "aten/src/ATen/native/Pow.h": (
        "src/tensor/power.rs", "Wrapping integral exponentiation with truncation for negative exponents",
    ),
    "aten/src/ATen/native/LossNLL.cpp": (
        "src/tensor.rs", "Unweighted mean cross-entropy with CPU F16 and BF16 NLL rounding",
    ),
    "aten/src/ATen/native/ReduceOps.cpp": (
        "src/tensor/reduction.rs;src/tensor/moments.rs;src/tensor/scan.rs;src/tensor/order.rs;src/tensor/typed/compare.rs",
        "Reduction axes and dtypes, extrema, corrected moments, cumulative operators, and whole-tensor equality",
    ),
    "aten/src/ATen/native/SharedReduceOps.h": (
        "src/tensor/reduction.rs;src/tensor/moments.rs",
        "First-index extrema and Welford moments",
    ),
    "aten/src/ATen/native/Sorting.cpp": (
        "src/tensor/order.rs;src/tensor/typed/order.rs;src/tensor/quantile.rs;src/tensor/typed/quantile.rs",
        "Sort, top-k, kth-value, median, and quantile interpolation on CPU and Meta",
    ),
    "aten/src/ATen/native/TensorAdvancedIndexing.cpp": (
        "src/tensor/indexing.rs;src/tensor/selection.rs;src/tensor/indexed_reduce.rs;src/tensor/typed/selection.rs;src/tensor/typed/advanced_index.rs;src/tensor/typed/indexed_reduce.rs;src/tensor/mask.rs;src/tensor/typed/mask.rs",
        "Single-axis and advanced indexing, flat writes, indexed reductions, masks, and nonzero coordinates",
    ),
    "aten/src/ATen/native/TensorAdvancedIndexingUtils.h": (
        "src/tensor/typed/advanced_index.rs",
        "Validates and broadcasts advanced indices and handles scalar masked assignment",
    ),
    "aten/src/ATen/native/IndexingUtils.h": (
        "src/tensor/typed/advanced_index.rs",
        "Expands multidimensional masks into coordinate vectors and groups adjacent indices",
    ),
    "aten/src/ATen/native/TensorCompare.cpp": (
        "src/tensor/mask.rs;src/tensor/typed/mask.rs;src/tensor/compare.rs;src/tensor/typed/compare.rs",
        "Conditional selection, scalar where overloads, closeness, and floating-point classification",
    ),
    "aten/src/ATen/native/BinaryOps.cpp": (
        "src/tensor/typed.rs;src/tensor/typed/arithmetic.rs;src/tensor/typed/compare.rs",
        "Pointwise arithmetic, rounded division, extrema, comparisons, logical operations, and integral bitwise operations",
    ),
    "aten/src/ATen/native/Scalar.cpp": (
        "src/tensor/typed.rs", "Typed CPU scalar extraction from a one-element tensor",
    ),
    "aten/src/ATen/native/prim_native_functions.cpp": (
        "src/tensor/typed/compare.rs", "Truth value of a one-element CPU tensor",
    ),
    "aten/src/ATen/native/TensorShape.cpp": (
        "src/tensor/axis.rs;src/tensor/layout.rs;src/tensor/views.rs;src/tensor/concatenate.rs;src/tensor/typed/views.rs",
        "Strided views, split and join operations, and axis permutations on CPU and Meta",
    ),
    "aten/src/ATen/native/TensorTransformations.cpp": (
        "src/tensor/typed/views.rs",
        "Views that promote scalars and tensors to a minimum rank",
    ),
    "aten/src/ATen/native/TensorConversions.cpp": (
        "src/tensor/layout.rs;src/tensor/typed.rs;src/tensor/meta.rs",
        "CPU and Meta dtype conversion, plus CPU-to-Meta transfer with default memory format",
    ),
    "aten/src/ATen/native/TensorFactories.cpp": (
        "src/tensor/typed.rs", "Strided CPU and Meta factories for zeros, ones, and scalar fills",
    ),
    "aten/src/ATen/native/TypeProperties.cpp": (
        "src/dtype.rs;src/tensor/typed.rs", "Dtype conversion rules, tensor rank, and wrapped-scalar promotion",
    ),
    "aten/src/ATen/native/UnaryOps.cpp": (
        "src/tensor/typed/power.rs;src/tensor/typed/unary.rs",
        "Typed unary shape and promotion rules, roots, angle conversion, and selected special aliases",
    ),
    "aten/src/ATen/native/cpu/BinaryOpsKernel.cpp": (
        "src/tensor/arithmetic.rs;src/tensor/compare.rs;src/tensor/transcendental.rs",
        "CPU pointwise arithmetic, comparisons, bitwise operations, and sigmoid and tanh pullbacks",
    ),
    "aten/src/ATen/native/cpu/PowKernel.cpp": (
        "src/tensor/power.rs", "CPU tensor power, scalar power, and scalar exponent specializations",
    ),
    "aten/src/ATen/native/cpu/UnaryOpsKernel.cpp": (
        "src/tensor/arithmetic.rs;src/tensor/compare.rs;src/tensor/power.rs;src/tensor/transcendental.rs",
        "CPU negation, bitwise complement, sign bits, roots, reciprocal, and transcendental kernels",
    ),
    "aten/src/ATen/native/cpu/LinearAlgebraKernel.cpp": (
        "src/tensor/matmul.rs", "Rank-one updates with numeric and boolean scaling",
    ),
    "c10/util/complex_math.h": (
        "src/dtype/complex.rs;src/tensor/power.rs;src/tensor/transcendental.rs",
        "Complex roots, powers, exponentials, logarithms, and trigonometric functions",
    ),
    "c10/util/generic_math.h": (
        "src/tensor/arithmetic.rs", "Floor division and remainder sign rules for integer and floating inputs",
    ),
    "aten/src/ATen/native/cpu/ScatterGatherKernel.cpp": (
        "src/tensor/selection.rs;src/tensor/indexed_reduce.rs",
        "Gather, scatter, and repeated-index reductions on typed CPU tensors with dense backward",
    ),
    "aten/src/ATen/native/cpu/IndexKernel.cpp": (
        "src/tensor/mask.rs", "CPU boolean masking, selection, and scatter on strided tensors",
    ),
    "aten/src/ATen/native/cpu/ComplexKernel.cpp": (
        "src/tensor/complex.rs", "Broadcasted construction from adjacent real and imaginary scalar types",
    ),
    "aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h": (
        "src/tensor/axis.rs", "Dense CPU log-softmax including last-axis reduced-precision intermediates",
    ),
    "aten/src/ATen/native/cpu/LogAddExp.h": (
        "src/tensor/scan.rs", "Real and complex log-add-exp for cumulative exponentials",
    ),
    "aten/src/ATen/native/cpu/ReduceOpsKernel.cpp": (
        "src/tensor/reduction.rs;src/tensor/moments.rs;src/tensor/scan.rs",
        "Dense CPU product, truth reductions, extrema, corrected moments, and scans",
    ),
    "aten/src/ATen/native/cpu/SortingKernel.cpp": (
        "src/tensor/order.rs", "Stable and unstable sorting of strided CPU lanes",
    ),
    "aten/src/ATen/native/cpu/SumKernel.cpp": (
        "src/tensor/reduction.rs",
        "Summation and NaN-masked summation across concrete strided axes",
    ),
    "aten/src/ATen/native/native_functions.yaml": (
        "scripts/operator_coverage.py", "Native overload coverage derived from the pinned schemas",
    ),
    "c10/core/GradMode.cpp": (
        "src/grad_mode.rs", "Thread-local reverse-mode recording with scoped restoration",
    ),
    "c10/core/MemoryFormat.h": (
        "src/tensor/concatenate.rs",
        "Channels-last stride recognition and output placement for dense CPU joins",
    ),
    "c10/core/Device.cpp": (
        "src/device.rs", "CPU, Meta, CUDA, and MPS device descriptors and name parsing",
    ),
    "c10/core/StorageImpl.h": (
        "src/tensor/storage.rs", "Shared typed CPU storage and value snapshots",
    ),
    "c10/core/ScalarType.cpp": (
        "src/dtype.rs", "Scalar metadata and promotion across thirteen supported CPU dtypes",
    ),
    "c10/core/TensorImpl.h": (
        "src/tensor.rs;src/tensor/layout.rs;src/tensor/storage.rs",
        "Dense typed CPU tensor metadata and shared version counters",
    ),
    "torch/_meta_registrations.py": (
        "src/tensor/meta.rs", "Strided Meta rules for selected elementwise operations, matmul, and sum",
    ),
    "torch/_refs/__init__.py": (
        "src/tensor/meta.rs;src/tensor/concatenate.rs;src/tensor/typed/arithmetic.rs;src/tensor/typed/power.rs",
        "Strided Meta concatenation, stacking, floor division, sign copying, and power",
    ),
    "torch/csrc/autograd/FunctionsManual.cpp": (
        "src/tensor/layout.rs;src/tensor/reduction.rs;src/tensor/moments.rs;src/tensor/arithmetic.rs;src/tensor/power.rs;src/tensor/transcendental.rs",
        "First-order view, reduction, arithmetic, power, and transcendental pullbacks",
    ),
    "torch/csrc/autograd/saved_variable.cpp": (
        "src/tensor/storage.rs;src/tensor/autograd.rs", "Saved tensor version validation before backward",
    ),
    "torch/csrc/autograd/utils/grad_layout_contract.h": (
        "src/tensor/meta.rs", "Gradient stride contract for dense scatter gradients on Meta leaves",
    ),
    "torch/headeronly/util/BFloat16.h": (
        "src/dtype/half.rs", "CPU bfloat16 storage, bit conversion, and scalar arithmetic",
    ),
    "torch/headeronly/util/Half.h": (
        "src/dtype/half.rs", "CPU IEEE binary16 storage, bit conversion, and scalar arithmetic",
    ),
    "torch/headeronly/util/complex.h": (
        "src/dtype/complex.rs", "Paired-component complex storage and scalar arithmetic",
    ),
    "torch/optim/sgd.py": (
        "src/optim.rs;src/tensor/inplace.rs", "Fixed-rate SGD with in-place parameter updates",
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
