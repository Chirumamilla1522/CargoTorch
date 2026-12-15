"""Compare the first Checkpoint 2 tensor rules with PyTorch 2.9.0."""

import unittest

import torch

from checkpoint1_parity import (
    DispatchError,
    Session,
    assert_matches,
    assert_rust_only,
    run_checkpoint,
)


aten = torch.ops.aten


class CheckpointTwo(unittest.TestCase):
    traces = {}

    def setUp(self):
        self.rust = self.enterContext(Session(self.executable))
        self.traces[self._testMethodName] = self.rust.trace

    def tearDown(self):
        assert_rust_only(self.rust.trace)

    def tensor(self, reference):
        return self.rust.tensor(
            reference.flatten().tolist(),
            reference.shape,
            requires_grad=reference.requires_grad,
        )

    def test_offset_views_survive_release_and_contiguous_copies_break_aliasing(self):
        rust = self.rust
        ref = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        base = self.tensor(ref)
        transposed = rust.call("aten::transpose.int", base, 0, 1)
        transposed_ref = ref.transpose(0, 1)
        view = rust.call("aten::slice.Tensor", transposed, 0, 1, None, 2)
        view_ref = transposed_ref[1::2]
        offset_contiguous = rust.call("aten::slice.Tensor", base, 0, 1, None, 1)
        offset_contiguous_ref = ref[1:]
        self.assertIs(rust.call("aten::contiguous", offset_contiguous), offset_contiguous)
        self.assertTrue(view.shares_storage(offset_contiguous))
        packed = rust.call("aten::contiguous", view)
        packed_ref = view_ref.contiguous()
        self.assertFalse(packed.shares_storage(view))
        assert_matches(view, view_ref)

        base.release()
        transposed.release()
        with self.assertRaisesRegex(DispatchError, "unknown tensor handle"):
            base.inspect()
        del ref, transposed_ref
        patch_ref = torch.full((2, 3), -7.0)
        patch = self.tensor(patch_ref)
        self.assertIs(rust.call("aten::copy_", view, patch), view)
        view_ref.copy_(patch_ref)
        assert_matches(view, view_ref)
        assert_matches(offset_contiguous, offset_contiguous_ref)
        assert_matches(packed, packed_ref)

    def test_expanded_writes_fail_without_changing_storage_or_version(self):
        rust = self.rust
        ref = torch.tensor([[1.0], [2.0]])
        base = self.tensor(ref)
        view = rust.call("aten::expand", base, (-1, 3))
        view_ref = ref.expand(-1, 3)
        source_ref = torch.ones(2, 3)
        source = self.tensor(source_ref)
        self.assertTrue(view.shares_storage(base))
        assert_matches(view, view_ref)

        for operator, args, reference_call in (
            ("aten::copy_", (view, source), lambda: view_ref.copy_(source_ref)),
            ("aten::add_.Tensor", (view, source), lambda: view_ref.add_(source_ref)),
            ("aten::add.out", (source, source, view),
             lambda: aten.add.out(source_ref, source_ref, out=view_ref)),
        ):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(RuntimeError, "written-to tensor"):
                    reference_call()
                with self.assertRaisesRegex(DispatchError, "same storage position"):
                    rust.call(operator, *args)
                assert_matches(base, ref)
                assert_matches(view, view_ref)

    def test_inplace_add_broadcasts_into_view_under_no_grad(self):
        rust = self.rust
        ref = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
        base = self.tensor(ref)
        view = rust.call("aten::transpose.int", base, 0, 1)
        view_ref = ref.T
        rhs_ref = torch.tensor([[2., -1.]], requires_grad=True)
        rhs = self.tensor(rhs_ref)

        with self.assertRaisesRegex(RuntimeError, "view of a leaf"):
            aten.add_.Tensor(view_ref, rhs_ref, alpha=-2)
        with self.assertRaisesRegex(DispatchError, "requires no_grad|autograd recording"):
            rust.call("aten::add_.Tensor", view, rhs, -2)
        assert_matches(base, ref)
        with torch.no_grad():
            aten.add_.Tensor(view_ref, rhs_ref, alpha=-2)
        self.assertIs(rust.call("aten::add_.Tensor", view, rhs, -2, record_grad=False), view)
        assert_matches(view, view_ref)
        assert_matches(base, ref)
        assert_matches(rhs, rhs_ref)

    def test_add_out_updates_strided_destination_and_exact_input_alias(self):
        rust = self.rust
        left_ref = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        right_ref = torch.tensor([10., 20., 30.])
        left, right = self.tensor(left_ref), self.tensor(right_ref)
        backing_ref = torch.zeros(3, 3)
        backing = self.tensor(backing_ref)
        out_ref = backing_ref.T[1:]
        out = rust.call("aten::slice.Tensor",
                        rust.call("aten::transpose.int", backing, 0, 1), 0, 1, None, 1)
        self.assertIs(aten.add.out(left_ref, right_ref, alpha=2, out=out_ref), out_ref)
        self.assertIs(rust.call("aten::add.out", left, right, out, 2), out)
        assert_matches(out, out_ref)
        assert_matches(backing, backing_ref)
        assert_matches(left, left_ref)

        aten.add.out(left_ref, right_ref, out=left_ref)
        self.assertIs(rust.call("aten::add.out", left, right, left), left)
        assert_matches(left, left_ref)

    def test_overlapping_writes_fail_and_disjoint_aliases_are_writable(self):
        rust = self.rust
        ref = torch.arange(6, dtype=torch.float32)
        base = self.tensor(ref)
        first_ref, shifted_ref, disjoint_ref = ref[:3], ref[1:4], ref[3:]
        first = rust.call("aten::slice.Tensor", base, 0, None, 3, 1)
        shifted = rust.call("aten::slice.Tensor", base, 0, 1, 4, 1)
        disjoint = rust.call("aten::slice.Tensor", base, 0, 3, None, 1)
        for operator, args, reference_call in (
            ("aten::copy_", (shifted, first), lambda: shifted_ref.copy_(first_ref)),
            ("aten::add_.Tensor", (shifted, first), lambda: shifted_ref.add_(first_ref)),
            ("aten::add.out", (first, first, shifted),
             lambda: aten.add.out(first_ref, first_ref, out=shifted_ref)),
        ):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(RuntimeError, "single memory location"):
                    reference_call()
                with self.assertRaisesRegex(DispatchError, "partially overlap"):
                    rust.call(operator, *args)
                assert_matches(base, ref)

        aten.add.out(first_ref, first_ref, out=disjoint_ref)
        self.assertTrue(first.shares_storage(disjoint))
        self.assertIs(rust.call("aten::add.out", first, first, disjoint), disjoint)
        assert_matches(base, ref)
        assert_matches(disjoint, disjoint_ref)

    def test_add_out_rejects_autograd_and_accepts_empty_and_nan_inputs(self):
        rust = self.rust
        left_ref = torch.tensor([float("nan"), 1.], requires_grad=True)
        rhs_ref = torch.tensor([2.])
        out_ref = torch.zeros(2)
        left, rhs, out = map(self.tensor, (left_ref, rhs_ref, out_ref))
        with self.assertRaisesRegex(RuntimeError, "automatic differentiation"):
            aten.add.out(left_ref, rhs_ref, out=out_ref)
        with self.assertRaisesRegex(DispatchError, "automatic differentiation"):
            rust.call("aten::add.out", left, rhs, out)
        assert_matches(out, out_ref)
        with torch.no_grad():
            aten.add.out(left_ref, rhs_ref, out=out_ref)
        rust.call("aten::add.out", left, rhs, out, record_grad=False)
        assert_matches(out, out_ref, equal_nan=True)

        empty_ref = torch.empty(0, 3)
        empty = self.tensor(empty_ref)
        broadcast_ref = torch.ones(1, 3)
        broadcast = self.tensor(broadcast_ref)
        actual = rust.call("aten::add.Tensor", empty, broadcast)
        assert_matches(actual, aten.add.Tensor(empty_ref, broadcast_ref))
        self.assertIs(rust.call("aten::add.out", empty, broadcast, empty), empty)
        aten.add.out(empty_ref, broadcast_ref, out=empty_ref)
        assert_matches(empty, empty_ref)

    def test_repeated_seeded_backward_through_chained_views(self):
        rust = self.rust
        ref = torch.tensor([[2.], [3.]], requires_grad=True)
        base = self.tensor(ref)
        expanded = rust.call("aten::expand", base, (2, 3))
        transposed = rust.call("aten::transpose.int", expanded, 0, 1)
        output = rust.call("aten::slice.Tensor", transposed, 0, None, 2, 1)
        output_ref = ref.expand(2, 3).T[:2]
        seed_source = torch.tensor([[1., 2.], [3., 4.]])
        seed = rust.call("aten::transpose.int", self.tensor(seed_source), 0, 1)
        expanded.release()
        transposed.release()
        assert_matches(output, output_ref)

        for _ in range(2):
            output.backward(seed)
            output_ref.backward(seed_source.T, retain_graph=True)
            assert_matches(base.grad, ref.grad, gradient_snapshot=True)
        wrong_shape = self.tensor(torch.ones(4))
        with self.assertRaisesRegex(RuntimeError, "Mismatch in shape"):
            output_ref.backward(torch.ones(4), retain_graph=True)
        with self.assertRaisesRegex(DispatchError, "gradient shape must match"):
            output.backward(wrong_shape)
        assert_matches(base.grad, ref.grad, gradient_snapshot=True)


if __name__ == "__main__":
    run_checkpoint(CheckpointTwo, __doc__)
