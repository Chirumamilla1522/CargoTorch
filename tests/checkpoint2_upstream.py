"""Run selected PyTorch 2.9.0 test bodies against the Rust Python entry point."""

import argparse
import ast
from collections import Counter
from copy import copy
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import traceback
from types import MethodType
from urllib.request import urlopen

import numpy as np
import torch as reference
from torch.testing._internal.common_utils import TestCase

from checkpoint1_parity import ROOT, assert_rust_only
from rutorch import Runtime, Tensor


COMMIT = "0fabc3ba44823f257e70ce397d989c8de5e362c1"
SOURCES = {
    "test_view_ops.py": "71a1357c7d2c547e8b5c97f08a5d3779c688b9dd9abf7e8c0984870da39bc1cb",
    "test_torch.py": "0b9e6ae927c81d39680ef70bfd5c943bd2710b5700a444b63609f531d0aa267a",
    "test_binary_ufuncs.py": "30e2d56b4c0c96bd4bae3f39d93fc094eaaa6989e2bc513de4591fd7e24be46d",
    "test_reductions.py": "3e215fe7c3d3eb8caa038af21278a12e70612eb43f2a632b26ba1ca2c2d5ea85",
    "test_linalg.py": "5851f85a6fad8e6e07465e4785af87c3dd36b5686014d6a496f4ccb5d6015828",
    "test_autograd.py": "3f205b5d685ed8335a3ffc77dd9ea07fe9c0fd6291a2e7ca44e89e4aadcf6ec7",
}

# Each tuple specifies a test source, class, body and explicit parameterizations.
# Accelerator, compiler and unrelated operators are covered by later checkpoints.
CASES = (
    ("test_view_ops.py", "TestViewOps", "test_expand_view", (("cpu",),)),
    ("test_view_ops.py", "TestViewOps", "test_expand_as_view", (("cpu",),)),
    ("test_view_ops.py", "TestViewOps", "test_transpose_view", (("cpu",),)),
    ("test_view_ops.py", "TestViewOps", "test_transpose_inplace_view", (("cpu",),)),
    ("test_view_ops.py", "TestViewOps", "test_conj_view_with_shared_memory", (("cpu",),)),
    ("test_view_ops.py", "TestOldViewOps", "test_transpose_invalid",
     (("cpu", Runtime.float32), ("meta", Runtime.float32))),
    ("test_torch.py", "TestTorch", "test_copy_transpose", ((),)),
    ("test_torch.py", "TestTorch", "test_copy_broadcast", ((),)),
    ("test_torch.py", "TestTorch", "test_copy_many_to_one", ((),)),
    ("test_torch.py", "TestDevicePrecision", "test_copy_broadcast", (("cpu",),)),
    ("test_torch.py", "TestTorch", "test_add_meta_scalar", ((),)),
    ("test_binary_ufuncs.py", "TestBinaryUfuncs", "test_add_broadcast_empty",
     (("cpu",), ("meta",))),
    ("test_binary_ufuncs.py", "TestBinaryUfuncs", "test_add", (("cpu",),)),
    ("test_reductions.py", "TestReductions", "test_sum_dim_reduction_uint8_overflow", (("cpu",),)),
    ("test_reductions.py", "TestReductions", "test_sum_all",
     (("cpu", Runtime.float32), ("cpu", Runtime.bool))),
    ("test_reductions.py", "TestReductions", "test_sum_out", (("cpu", Runtime.float32),)),
    ("test_linalg.py", "TestLinalg", "test_matmul_small_brute_force_1d_Nd",
     (("cpu", Runtime.float32), ("cpu", Runtime.int64), ("cpu", Runtime.complex64))),
    ("test_linalg.py", "TestLinalg", "test_matmul_small_brute_force_2d_Nd", (("cpu", Runtime.float32),)),
    ("test_linalg.py", "TestLinalg", "test_matmul_small_brute_force_3d_Nd", (("cpu", Runtime.float32),)),
    ("test_linalg.py", "TestLinalg", "test_matmul_out_kernel_errors_with_autograd",
     (("cpu", Runtime.float32), ("meta", Runtime.float32))),
    ("test_autograd.py", "TestAutogradDeviceType", "test_copy_", (("cpu",),)),
    ("test_autograd.py", "TestAutograd", "test_slice_expanded_v", ((),)),
    ("test_autograd.py", "TestAutograd", "test_no_requires_grad_inplace", ((),)),
    ("test_autograd.py", "TestAutograd", "test_inplace_on_view_leaf_errors", ((),)),
)


def read_source(name, root, download):
    path = root / "test" / name
    if download:
        url = f"https://raw.githubusercontent.com/pytorch/pytorch/{COMMIT}/test/{name}"
        with urlopen(url, timeout=30) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SOURCES[name]:
        raise ValueError(f"{name} does not match PyTorch {COMMIT}")
    return ast.parse(data, filename=str(path))


def body(tree, filename, class_name, method_name, namespace):
    match = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in match.body
                  if isinstance(node, ast.FunctionDef) and node.name == method_name)
    # The upstream decorators register devices and dtypes with PyTorch's test
    # harness. The case manifest supplies those parameters to the original body.
    method = copy(method)
    method.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, filename, "exec", flags=0, dont_inherit=True), namespace)
    return namespace[method_name], method.lineno


class Assertions(TestCase):
    def is_view_of(self, base, view):
        return view.is_view_of(base)

    def assertEqual(self, first, second, msg=None, **options):
        def snapshot(value):
            if not isinstance(value, Tensor):
                return value
            dtype = getattr(reference, str(value.dtype))
            if value.device == "meta":
                return reference.empty_strided(value.shape, value.stride(), device="meta", dtype=dtype)
            return reference.tensor(value.tolist(), dtype=dtype).reshape(value.shape)

        super().assertEqual(snapshot(first), snapshot(second), msg, **options)


def run_case(runtime, tree, source, class_name, method, arguments):
    def make_tensor(shape, *, device="cpu", dtype=Runtime.float32, noncontiguous=False):
        shape = tuple(shape)
        backing_shape = (*shape[:-1], shape[-1] * 2) if shape and noncontiguous else shape
        if dtype in (Runtime.int64, Runtime.int8):
            tensor = runtime._random_tensor(backing_shape, lambda: runtime._random.randrange(-3, 4),
                                            dtype, device, False)
        else:
            tensor = runtime.randn(backing_shape, dtype=dtype, device=device)
        if shape and noncontiguous:
            return tensor[(slice(None),) * (len(shape) - 1) + (slice(None, None, 2),)]
        return tensor

    namespace = {
        "torch": runtime, "np": np, "product": product, "partial": partial,
        "floating_types_and": lambda *extra: (Runtime.float32, Runtime.float64, *extra),
        "floating_and_complex_types": lambda: (Runtime.float32, Runtime.float64, Runtime.complex64, Runtime.complex128),
        "_rand_shape": lambda rank, min_size, max_size: tuple(runtime._random.randint(min_size, max_size) for _ in range(rank)),
        "_generate_input": lambda shape, dtype, device, _: make_tensor(shape, device=device, dtype=dtype),
        "make_tensor": make_tensor,
        "_make_tensor": lambda shape, dtype, device: make_tensor(shape, dtype=dtype, device=device),
    }
    assertions = Assertions()
    filename = f"test/{source}"
    if method.startswith("test_matmul_small_brute_force"):
        for helper in ("check_single_matmul", "gen_sizes_matmul"):
            fn, _ = body(tree, filename, class_name, helper, namespace)
            setattr(assertions, helper, MethodType(fn, assertions))
    fn, line = body(tree, filename, class_name, method, namespace)
    fn(assertions, *arguments)
    assert_rust_only(runtime.session.trace)
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=ROOT / "upstream/pytorch")
    parser.add_argument("--download", action="store_true", help="fetch the verified test sources")
    parser.add_argument("--executable", type=Path, default=ROOT / "target/debug/examples/checkpoint1")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if reference.__version__.split("+", 1)[0] != "2.9.0":
        parser.error("the comparison harness requires PyTorch 2.9.0")
    sources = {name: read_source(name, args.upstream, args.download) for name in SOURCES}
    results = []
    for source, class_name, method, parameterizations in CASES:
        for arguments in parameterizations:
            result = {"source": f"test/{source}", "test": f"{class_name}.{method}",
                      "parameters": arguments}
            with Runtime(args.executable) as runtime:
                try:
                    result["line"] = run_case(runtime, sources[source], source, class_name, method, arguments)
                    result["status"] = "passed"
                except Exception:
                    result.update(status="failed", failure=traceback.format_exc())
                    print(result["failure"], file=sys.stderr)
                result["rust_dispatches"] = dict(Counter(
                    entry["operator"] for entry in runtime.session.trace
                    if entry["implementation"] == "rust"
                ))
            results.append(result)
            print(result["status"], result["test"], *arguments, flush=True)
    passed = sum(result["status"] == "passed" for result in results)
    print(f"Upstream PyTorch 2.9.0 through Rust: {passed}/{len(results)} cases passed", flush=True)
    if args.report:
        args.report.write_text(json.dumps({"upstream_commit": COMMIT, "source_sha256": SOURCES,
                                           "cases": results}, indent=2) + "\n")
    return int(passed != len(results))


if __name__ == "__main__":
    sys.exit(main())
