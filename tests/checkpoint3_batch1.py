"""CPU and Meta parity for Checkpoint 3 factories, pointwise operations and reductions."""

import sys
import unittest

import torch

from checkpoint1_parity import ROOT, DispatchError, assert_matches, assert_rust_only, run_checkpoint
from rutorch import Runtime, Tensor

sys.path.insert(0, str(ROOT / "scripts"))
from operator_coverage import CHECKPOINT3_BATCH1_OPERATORS


class CheckpointThreeBatchOne(unittest.TestCase):
    traces = {}

    def setUp(self):
        self.rust = self.enterContext(Runtime(self.executable))
        self.traces[self._testMethodName] = self.rust.session.trace

    def tearDown(self):
        assert_rust_only(self.rust.session.trace)

    @classmethod
    def tearDownClass(cls):
        passed = {entry["operator"] for trace in cls.traces.values() for entry in trace
                  if entry["implementation"] == "rust" and entry["status"] == "passed"}
        missing = {f"aten::{name}" for name in CHECKPOINT3_BATCH1_OPERATORS} - passed
        if missing:
            raise AssertionError(f"Batch 1 overloads without a successful Rust dispatch: {sorted(missing)}")

    def tensor(self, reference):
        data = [] if reference.is_meta else reference.flatten().tolist()
        handle = self.rust.session.tensor(data, reference.shape, dtype=reference.dtype,
                                          device=reference.device, requires_grad=reference.requires_grad)
        return Tensor(self.rust, handle)

    def matches(self, actual, expected, **kwargs):
        assert_matches(actual._handle, expected, **kwargs)

    def test_factories_allocate_cpu_values_and_meta_shapes(self):
        rust = self.rust
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                self.matches(rust.zeros(2, 0, 3, dtype=rust.int16, device=device),
                             torch.zeros(2, 0, 3, dtype=torch.int16, device=device))
                self.matches(rust.ones(2, 3, dtype=rust.float64, device=device, requires_grad=True),
                             torch.ones(2, 3, dtype=torch.float64, device=device, requires_grad=True))
                self.matches(rust.full((2,), True, device=device),
                             torch.full((2,), True, device=device))
                self.matches(rust.full((), 2**40, device=device),
                             torch.full((), 2**40, device=device))
                self.matches(rust.full((2, 3), 2 + 3j, device=device),
                             torch.full((2, 3), 2 + 3j, device=device))

                # Compare empty metadata on both devices. CPU allocation values are unspecified upstream.
                empty = rust.empty(2, 3, dtype=rust.bfloat16, device=device)
                expected = torch.empty(2, 3, dtype=torch.bfloat16, device=device)
                self.assertEqual(empty.shape, tuple(expected.shape))
                self.assertEqual(empty.stride(), expected.stride())
                self.assertEqual(empty.dtype, rust.bfloat16)
                self.assertEqual(empty.device, device)
                broken = rust.empty_strided((2, 3), (1, 4), dtype=rust.float16, device=device)
                broken_ref = torch.empty_strided((2, 3), (1, 4), dtype=torch.float16, device=device)
                self.assertEqual(broken.shape, tuple(broken_ref.shape))
                self.assertEqual(broken.stride(), broken_ref.stride())
                self.assertEqual(broken.is_contiguous(), broken_ref.is_contiguous())
                broken.copy_(rust.ones(2, 3, dtype=rust.float16, device=device))
                broken_ref.copy_(torch.ones(2, 3, dtype=torch.float16, device=device))
                self.matches(broken, broken_ref)

    def test_like_factories_preserve_dense_stride_order_with_overrides(self):
        rust = self.rust
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                source = rust.ones(2, 3, dtype=rust.float64, device=device).T
                reference = torch.ones(2, 3, dtype=torch.float64, device=device).T
                empty = rust.empty_like(source)
                self.assertFalse(empty.shares_storage(source))
                self.assertEqual(empty.stride(), torch.empty_like(reference).stride())
                self.matches(rust.zeros_like(source, dtype=rust.int32),
                             torch.zeros_like(reference, dtype=torch.int32))
                self.matches(rust.ones_like(source, requires_grad=True),
                             torch.ones_like(reference, requires_grad=True))
                self.matches(rust.full_like(source, 1-3j, dtype=rust.complex64),
                             torch.full_like(reference, 1-3j, dtype=torch.complex64))
        self.matches(rust.zeros_like(rust.ones(2, 3), device="meta"),
                     torch.zeros_like(torch.ones(2, 3), device="meta"))

    def test_conversion_identity_copy_cast_and_device_selection(self):
        rust = self.rust
        reference = torch.tensor([[1., -2., 3.], [4., 5., -6.]], requires_grad=True).T
        base = rust.tensor([[1., -2., 3.], [4., 5., -6.]], requires_grad=True)
        view = base.T
        self.assertIs(view.to(rust.float32), view)
        self.assertIs(view.to(device="cpu"), view)
        copied = view.to(copy=True)
        self.assertIsNot(copied, view)
        self.assertFalse(copied.shares_storage(view))
        self.matches(copied, reference.to(copy=True))
        self.matches(view.to(rust.float64), reference.to(torch.float64))
        self.matches(view.to(rust.int32), reference.to(torch.int32))
        meta = view.to(rust.float64, device="meta")
        self.matches(meta, reference.to(dtype=torch.float64, device="meta"))
        with self.assertRaises(RuntimeError):
            reference.to("meta").to("cpu")
        with self.assertRaisesRegex(DispatchError, "copy values out of a meta tensor"):
            meta.to("cpu")

    def test_arithmetic_tensor_scalar_broadcasting_and_backward(self):
        rust = self.rust
        left_ref = torch.tensor([[1., -3.], [4., 2.]], dtype=torch.float64, requires_grad=True)
        right_ref = torch.tensor([2., 0.5], dtype=torch.float32, requires_grad=True)
        left, right = self.tensor(left_ref), self.tensor(right_ref)
        self.matches(left.sub(right, alpha=-2), left_ref.sub(right_ref, alpha=-2))
        self.matches(left.sub(3, alpha=2), left_ref.sub(3, alpha=2))
        self.matches(left.mul(right), left_ref.mul(right_ref))
        self.matches(left.mul(3), left_ref.mul(3))
        self.matches(left.div(right), left_ref.div(right_ref))
        self.matches(left.div(2), left_ref.div(2))
        result = left.sub(right, alpha=2).mul(right).div(3).sum()
        expected = ((left_ref - 2 * right_ref) * right_ref / 3).sum()
        result.backward()
        expected.backward()
        self.matches(left.grad, left_ref.grad, gradient_snapshot=True)
        self.matches(right.grad, right_ref.grad, gradient_snapshot=True)
        ints = torch.tensor([127, -128], dtype=torch.int8)
        self.matches(self.tensor(ints).sub(1, alpha=128), ints.sub(1, alpha=128))
        with self.assertRaisesRegex(RuntimeError, "overflow"):
            ints.sub(1, alpha=-128)
        with self.assertRaisesRegex(DispatchError, "cannot be represented"):
            self.tensor(ints).sub(1, alpha=-128)
        self.matches(self.tensor(ints).div(2), ints.div(2))

    def test_pointwise_math_and_meta_broadcasts(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                reference = torch.tensor([[1., 4., 9.], [16., 25., 36.]], device=device).T
                value = self.rust.tensor([[1., 4., 9.], [16., 25., 36.]], device=device).T
                for operation in ("sqrt", "log", "exp", "square", "sigmoid", "tanh"):
                    with self.subTest(operation=operation):
                        input_tensor = value.div(8)
                        self.matches(getattr(input_tensor, operation)(),
                                     getattr(reference.div(8), operation)())
                rhs_ref = torch.tensor([[5., 15.]], device=device)
                rhs = self.tensor(rhs_ref)
                for operation in ("minimum", "maximum", "logical_and", "logical_or", "logical_xor"):
                    self.matches(value._call(operation, rhs), getattr(torch, operation)(reference, rhs_ref))
                self.matches(value.sub(rhs, alpha=0.5), reference.sub(rhs_ref, alpha=0.5))
                self.matches(value.mul(rhs), reference.mul(rhs_ref))
                self.matches(value.div(rhs), reference.div(rhs_ref))
        int_ref = torch.tensor([0, 1, 2], dtype=torch.int32)
        self.matches(self.tensor(int_ref).exp(), int_ref.exp())

    def test_comparisons_cover_tensor_scalar_empty_and_nan_cases(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                reference = torch.tensor([[float("nan")], [-2.], [3.]], device=device)
                rhs_ref = torch.tensor([0, 3, 4], dtype=torch.int64, device=device)
                value, rhs = self.tensor(reference), self.tensor(rhs_ref)
                for name in ("eq", "ne", "lt", "le", "gt", "ge"):
                    with self.subTest(operation=name):
                        self.matches(getattr(value, name)(rhs), getattr(reference, name)(rhs_ref))
                        self.matches(getattr(value, name)(1.5), getattr(reference, name)(1.5))
                empty_ref = torch.empty(3, 0, device=device)
                empty = self.rust.empty(3, 0, device=device)
                self.matches(empty.ge(value), empty_ref.ge(reference))
        reference = torch.tensor([-0., 0., -float("inf"), float("inf"), float("nan")])
        value = self.tensor(reference)
        for name in ("isinf", "isnan", "isfinite", "signbit", "logical_not"):
            self.matches(getattr(value, name)(), getattr(torch, name)(reference))

    def test_reductions_include_dtype_overrides_empty_identities_and_meta_shapes(self):
        rust = self.rust
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                reference = torch.tensor([[2., 3.], [4., 5.]], device=device)
                value = self.tensor(reference)
                self.matches(value.mean(dtype=rust.float64), reference.mean(dtype=torch.float64))
                self.matches(value.mean(0, keepdim=True), reference.mean(0, keepdim=True))
                self.matches(value.prod(), reference.prod())
                self.matches(value.prod(1, keepdim=True), reference.prod(1, keepdim=True))
                self.matches(value.min(), reference.min())
                self.matches(value.max(), reference.max())
                for name in ("amin", "amax", "logsumexp"):
                    self.matches(value._call(name, (-1,), True),
                                 getattr(torch, name)(reference, dim=(-1,), keepdim=True))
                for name in ("nansum", "nanmean"):
                    self.matches(value._call(name, (0,), True, rust.float64),
                                 getattr(torch, name)(reference, dim=(0,), keepdim=True, dtype=torch.float64))
                uint_ref = torch.tensor([[0, 1], [2, 3]], dtype=torch.uint8, device=device)
                uint = self.tensor(uint_ref)
                self.matches(uint.all(), uint_ref.all())
                self.matches(uint.any(), uint_ref.any())
                self.matches(uint.all((0,), keepdim=True), uint_ref.all((0,), keepdim=True))
                self.matches(uint.any(()), uint_ref.any(()))
                empty_ref = torch.empty(2, 0, 3, device=device)
                empty = rust.empty(2, 0, 3, device=device)
                self.matches(empty.sum(1), empty_ref.sum(1))
                self.matches(empty.prod(1), empty_ref.prod(1))
                self.matches(empty.mean(1), empty_ref.mean(1), equal_nan=True)
                self.matches(empty.all(1), empty_ref.all(1))
                self.matches(empty.any(1), empty_ref.any(1))

    def test_validation_rejects_invalid_shapes_and_dtypes(self):
        rust = self.rust
        with self.assertRaises(RuntimeError):
            torch.empty_strided((2, 3), (2,))
        with self.assertRaisesRegex(DispatchError, "expected 2 values"):
            rust.empty_strided((2, 3), (2,))
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                integers = rust.ones(2, device=device, dtype=rust.int32)
                with self.assertRaises(RuntimeError):
                    torch.ones(2, device=device, dtype=torch.int32).mean()
                with self.assertRaisesRegex(DispatchError, "dtype"):
                    integers.mean()
                with self.assertRaises(RuntimeError):
                    torch.ones(2, 3, device=device).mul(torch.ones(4, device=device))
                with self.assertRaisesRegex(DispatchError, "broadcast"):
                    rust.ones(2, 3, device=device).mul(rust.ones(4, device=device))
        with self.assertRaises(RuntimeError):
            torch.ones(2, dtype=torch.bool).sub(True)
        with self.assertRaisesRegex(DispatchError, "boolean"):
            rust.ones(2, dtype=rust.bool).sub(True)
        self.matches(rust.ones(2, device="meta", dtype=rust.bool).sub(True),
                     torch.ones(2, device="meta", dtype=torch.bool).sub(True))


if __name__ == "__main__":
    run_checkpoint(CheckpointThreeBatchOne, __doc__)
