"""Compare the first Checkpoint 2 tensor rules with PyTorch 2.9.0."""

from concurrent.futures import ThreadPoolExecutor
import unittest
import warnings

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
            () if reference.is_meta else reference.flatten().tolist(),
            reference.shape,
            requires_grad=reference.requires_grad,
            dtype=reference.dtype,
            device=reference.device,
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
        with self.assertRaisesRegex(DispatchError, "view of a leaf"):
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
                with self.assertRaisesRegex(DispatchError, "partially overlap|overlaps an input"):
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
            output.backward(seed, retain_graph=True)
            output_ref.backward(seed_source.T, retain_graph=True)
            assert_matches(base.grad, ref.grad, gradient_snapshot=True)
        wrong_shape = self.tensor(torch.ones(4))
        with self.assertRaisesRegex(RuntimeError, "Mismatch in shape"):
            output_ref.backward(torch.ones(4), retain_graph=True)
        with self.assertRaisesRegex(DispatchError, "gradient shape.*must match"):
            output.backward(wrong_shape)
        assert_matches(base.grad, ref.grad, gradient_snapshot=True)

    def test_add_out_resizes_a_view_and_grows_shared_storage(self):
        rust = self.rust
        backing_ref = torch.tensor([10., 20., 30.], dtype=torch.float64)
        backing = self.tensor(backing_ref)
        out_ref = backing_ref[1:2]
        out = rust.call("aten::slice.Tensor", backing, 0, 1, 2, 1)
        alias_ref = backing_ref[1:]
        alias = rust.call("aten::slice.Tensor", backing, 0, 1, None, 1)
        left_ref = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        right_ref = torch.tensor([5, 10], dtype=torch.int32)
        left, right = map(self.tensor, (left_ref, right_ref))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            aten.add.out(left_ref, right_ref, out=out_ref)
        self.assertIs(rust.call("aten::add.out", left, right, out), out)
        self.assertTrue(out.shares_storage(backing))
        assert_matches(out, out_ref)
        assert_matches(alias, alias_ref)
        assert_matches(backing, backing_ref)

        bad_out_ref = torch.zeros(2, 2, dtype=torch.int32)
        bad_out = self.tensor(bad_out_ref)
        with self.assertRaisesRegex(RuntimeError, "can't be cast"):
            aten.add.out(left_ref, right_ref, out=bad_out_ref)
        with self.assertRaisesRegex(DispatchError, "can't be cast"):
            rust.call("aten::add.out", left, right, bad_out)
        assert_matches(bad_out, bad_out_ref)

    def test_reduction_and_matmul_out_variants_resize_and_validate_dtype(self):
        rust = self.rust
        left_ref = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        right_ref = torch.arange(6, dtype=torch.float64).reshape(3, 2)
        left, right = map(self.tensor, (left_ref, right_ref))
        for operator, make_args, reference_call, dtype in (
            ("aten::sum.out", lambda out: (left, out, "float32"),
             lambda out: aten.sum.out(left_ref, dtype=torch.float32, out=out), torch.float32),
            ("aten::sum.IntList_out", lambda out: (left, (1,), True, out),
             lambda out: aten.sum.IntList_out(left_ref, [1], True, out=out), torch.float64),
            ("aten::matmul.out", lambda out: (left, right, out),
             lambda out: aten.matmul.out(left_ref, right_ref, out=out), torch.float64),
        ):
            with self.subTest(operator=operator):
                out_ref = torch.empty(0, dtype=dtype)
                out = self.tensor(out_ref)
                reference_call(out_ref)
                self.assertIs(rust.call(operator, *make_args(out)), out)
                assert_matches(out, out_ref)

        wrong_dtype_ref = torch.empty(0, dtype=torch.float32)
        wrong_dtype = self.tensor(wrong_dtype_ref)
        with self.assertRaises(RuntimeError):
            aten.matmul.out(left_ref, right_ref, out=wrong_dtype_ref)
        with self.assertRaisesRegex(DispatchError, "result dtype"):
            rust.call("aten::matmul.out", left, right, wrong_dtype)
        assert_matches(wrong_dtype, wrong_dtype_ref)

    def test_promotion_wrapped_scalars_and_integer_overflow(self):
        rust = self.rust
        i8_ref = torch.tensor([127, -128], dtype=torch.int8)
        i8 = self.tensor(i8_ref)
        i64_ref = torch.tensor(1, dtype=torch.int64)
        i64 = self.tensor(i64_ref)
        assert_matches(rust.call("aten::add.Tensor", i8, i64), aten.add.Tensor(i8_ref, i64_ref))
        assert_matches(rust.call("aten::add.Scalar", i8, 1), aten.add.Scalar(i8_ref, 1))
        assert_matches(rust.call("aten::add.Scalar", i8, 0.25), aten.add.Scalar(i8_ref, 0.25))

        huge_ref = torch.tensor([2**63 - 1], dtype=torch.int64)
        huge = self.tensor(huge_ref)
        assert_matches(rust.call("aten::add.Scalar", huge, 1), aten.add.Scalar(huge_ref, 1))
        assert_matches(rust.call("aten::sum", i8), aten.sum.default(i8_ref))
        assert_matches(rust.call("aten::add_.Scalar", i8, 1), aten.add_.Scalar(i8_ref, 1))
        out_ref = torch.empty(0)
        out = self.tensor(out_ref)
        assert_matches(rust.call("aten::add.Scalar_out", i8, 0.5, out),
                       aten.add.Scalar_out(i8_ref, 0.5, out=out_ref))

        with self.assertRaisesRegex(RuntimeError, "alpha must not be a floating"):
            aten.add.Scalar(i8_ref, 1, 0.5)
        with self.assertRaisesRegex(DispatchError, "alpha must not be a floating"):
            rust.call("aten::add.Scalar", i8, 1, 0.5)

    def test_complex_conjugate_view_updates_base_and_can_materialize(self):
        rust = self.rust
        ref = torch.tensor([[1+2j, 3-4j], [5+6j, 7+8j]], dtype=torch.complex128)
        base = self.tensor(ref)
        view_ref = ref.T.conj()
        view = rust.call("aten::conj", rust.call("aten::transpose.int", base, 0, 1))
        self.assertTrue(view.shares_storage(base))
        assert_matches(view, view_ref)
        copy_ref = view_ref.resolve_conj()
        copy = rust.call("aten::resolve_conj", view)
        self.assertFalse(copy.shares_storage(view))

        real_ref = torch.tensor([10., 30.])
        real = self.tensor(real_ref)
        rust.call("aten::copy_", view, real)
        view_ref.copy_(real_ref)
        assert_matches(view, view_ref)
        assert_matches(base, ref)
        assert_matches(copy, copy_ref)
        assert_matches(rust.call("aten::add.Scalar", view, 2-3j, 0.5+1j),
                       aten.add.Scalar(view_ref, 2-3j, 0.5+1j))

    def test_meta_device_selects_cpu_scalars_and_rejects_cpu_vectors(self):
        rust = self.rust
        meta_ref = torch.empty(1, 3, dtype=torch.float32, device="meta")
        meta = self.tensor(meta_ref)
        scalar_ref = torch.tensor(2., dtype=torch.float64)
        scalar = self.tensor(scalar_ref)
        assert_matches(rust.call("aten::add.Tensor", scalar, meta), aten.add.Tensor(scalar_ref, meta_ref))
        assert_matches(rust.call("aten::sum", meta, "float64"), aten.sum.default(meta_ref, dtype=torch.float64))
        matrix_ref = torch.empty(3, 2, device="meta")
        matrix = self.tensor(matrix_ref)
        assert_matches(rust.call("aten::matmul", meta, matrix), aten.matmul.default(meta_ref, matrix_ref))

        vector_ref = torch.ones(3)
        vector = self.tensor(vector_ref)
        with self.assertRaisesRegex(RuntimeError, "device"):
            aten.add.Tensor(meta_ref, vector_ref)
        with self.assertRaisesRegex(DispatchError, "device"):
            rust.call("aten::add.Tensor", meta, vector)

    def test_transpose_inplace_replaces_metadata_and_keeps_existing_views(self):
        rust = self.rust
        ref = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        base = self.tensor(ref)
        previous_ref = ref[:]
        previous = rust.call("aten::slice.Tensor", base, 0, None, None, 1)
        self.assertIs(rust.call("aten::transpose_", base, 0, 1), base)
        self.assertIs(aten.transpose_.default(ref, 0, 1), ref)
        self.assertTrue(previous.shares_storage(base))
        assert_matches(base, ref)
        assert_matches(previous, previous_ref)

    def test_backward_releases_saved_tensors_by_default(self):
        rust = self.rust
        a_ref = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        b_ref = torch.ones(2, 2, requires_grad=True)
        a, b = map(self.tensor, (a_ref, b_ref))
        loss = rust.call("aten::sum", rust.call("aten::matmul", a, b))
        reference = (a_ref @ b_ref).sum()
        loss.backward(retain_graph=True)
        reference.backward(retain_graph=True)
        loss.backward()
        reference.backward()
        with self.assertRaisesRegex(RuntimeError, "second time"):
            reference.backward()
        with self.assertRaisesRegex(DispatchError, "saved tensors were freed"):
            loss.backward()
        assert_matches(a.grad, a_ref.grad, gradient_snapshot=True)
        assert_matches(b.grad, b_ref.grad, gradient_snapshot=True)

    def test_shared_session_serializes_concurrent_inplace_calls(self):
        rust = self.rust
        tensor = self.tensor(torch.zeros(8))
        with ThreadPoolExecutor(max_workers=4) as threads:
            results = list(threads.map(lambda _: rust.call("aten::add_.Scalar", tensor, 1), range(24)))
        self.assertTrue(all(result is tensor for result in results))
        reference = torch.zeros(8)
        for _ in results:
            reference.add_(1)
        assert_matches(tensor, reference)

    def test_tracked_add_through_view_rebases_live_aliases_and_preserves_old_graph(self):
        rust = self.rust
        x_ref = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
        src_ref = torch.tensor([2., 4.], requires_grad=True)
        x, src = map(self.tensor, (x_ref, src_ref))
        base_ref = x_ref + x_ref
        base = rust.call("aten::add.Tensor", x, x)
        sibling_ref = base_ref.T
        sibling = rust.call("aten::transpose.int", base, 0, 1)
        view_ref = base_ref[:, 1:]
        view = rust.call("aten::slice.Tensor", base, 1, 1, None, 1)
        previous_ref = sibling_ref.sum()
        previous = rust.call("aten::sum", sibling)
        view_ref.add_(src_ref, alpha=3)
        self.assertIs(rust.call("aten::add_.Tensor", view, src, 3), view)
        assert_matches(base, base_ref)
        assert_matches(sibling, sibling_ref)
        assert_matches(view, view_ref)

        previous.backward()
        previous_ref.backward()
        self.assertIsNone(src.grad)
        self.assertIsNone(src_ref.grad)
        rust.call("aten::sum", sibling).backward()
        sibling_ref.sum().backward()
        assert_matches(x.grad, x_ref.grad, gradient_snapshot=True)
        assert_matches(src.grad, src_ref.grad, gradient_snapshot=True)

    def test_tracked_copy_through_view_clears_gradients_at_overwritten_positions(self):
        rust = self.rust
        x_ref = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
        src_ref = torch.tensor([3., 6.], dtype=torch.float64, requires_grad=True)
        x, src = map(self.tensor, (x_ref, src_ref))
        base_ref = x_ref + x_ref
        base = rust.call("aten::add.Tensor", x, x)
        view_ref = base_ref[:, 1:]
        view = rust.call("aten::slice.Tensor", base, 1, 1, None, 1)
        self.assertIs(rust.call("aten::copy_", view, src), view)
        view_ref.copy_(src_ref)
        assert_matches(base, base_ref)
        rust.call("aten::sum", base).backward()
        base_ref.sum().backward()
        assert_matches(x.grad, x_ref.grad, gradient_snapshot=True)
        assert_matches(src.grad, src_ref.grad, gradient_snapshot=True)

    def test_second_derivative_through_matmul_and_chained_views(self):
        rust = self.rust
        x_ref = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        y_ref = torch.tensor([[2., 4.], [1., 5.]], requires_grad=True)
        x, y = map(self.tensor, (x_ref, y_ref))
        view_ref = x_ref.T[:, :1].expand(2, 2)
        view = rust.call("aten::transpose.int", x, 0, 1)
        view = rust.call("aten::slice.Tensor", view, 1, 0, 1, 1)
        view = rust.call("aten::expand", view, (2, 2))
        product = rust.call("aten::matmul", view, y)
        loss = rust.call("aten::sum", product)
        reference = (view_ref @ y_ref).sum()

        first = loss.gradient_with_graph(x)
        (first_ref,) = torch.autograd.grad(reference, x_ref, create_graph=True)
        assert_matches(first, first_ref)
        second = rust.call("aten::sum", first).gradient_with_graph(y)
        (second_ref,) = torch.autograd.grad(first_ref.sum(), y_ref)
        assert_matches(second, second_ref)
        self.assertIsNone(x.grad)
        self.assertIsNone(y.grad)

    def test_batched_matmul_double_backward_accepts_an_explicit_seed(self):
        rust = self.rust
        a_ref = torch.tensor([1., 2., 3.], dtype=torch.float64, requires_grad=True)
        b_ref = torch.arange(12, dtype=torch.float64).reshape(2, 3, 2).requires_grad_()
        seed_ref = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64)
        a, b, seed = map(self.tensor, (a_ref, b_ref, seed_ref))
        output = rust.call("aten::matmul", a, b)
        (first_ref,) = torch.autograd.grad(a_ref @ b_ref, a_ref, seed_ref, create_graph=True)
        first = output.gradient_with_graph(a, seed)
        assert_matches(first, first_ref)
        second = rust.call("aten::sum", first).gradient_with_graph(b)
        (second_ref,) = torch.autograd.grad(first_ref.sum(), b_ref)
        assert_matches(second, second_ref)

    def test_tracked_transpose_inplace_backpropagates_and_preserves_sibling_layout(self):
        rust = self.rust
        ref = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_()
        leaf = self.tensor(ref)
        base_ref = ref + ref
        base = rust.call("aten::add.Tensor", leaf, leaf)
        sibling_ref = base_ref[:]
        sibling = rust.call("aten::slice.Tensor", base, 0, None, None, 1)
        with self.assertRaisesRegex(RuntimeError, "leaf Variable"):
            ref.transpose_(0, 1)
        with self.assertRaisesRegex(DispatchError, "trainable leaf"):
            rust.call("aten::transpose_", leaf, 0, 1)
        base_ref.transpose_(0, 1)
        self.assertIs(rust.call("aten::transpose_", base, 0, 1), base)
        assert_matches(base, base_ref)
        assert_matches(sibling, sibling_ref)
        seed_ref = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        base.backward(self.tensor(seed_ref))
        base_ref.backward(seed_ref)
        assert_matches(leaf.grad, ref.grad, gradient_snapshot=True)

    def test_second_derivative_through_tracked_view_write(self):
        rust = self.rust
        x_ref = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        source_ref = torch.tensor([3.], requires_grad=True)
        weights_ref = torch.tensor([[2., 4.], [1., 5.]], requires_grad=True)
        x, source, weights = map(self.tensor, (x_ref, source_ref, weights_ref))
        base_ref = x_ref + x_ref
        base = rust.call("aten::add.Tensor", x, x)
        view = rust.call("aten::slice.Tensor", base, 1, 1, None, 1)
        view_ref = base_ref[:, 1:]
        view_ref.copy_(source_ref)
        rust.call("aten::copy_", view, source)
        assert_matches(view, view_ref)

        objective_ref = (view_ref.T @ weights_ref).sum()
        transposed = rust.call("aten::transpose.int", view, 0, 1)
        product = rust.call("aten::matmul", transposed, weights)
        objective = rust.call("aten::sum", product)
        first = objective.gradient_with_graph(source)
        (first_ref,) = torch.autograd.grad(objective_ref, source_ref, create_graph=True)
        assert_matches(first, first_ref)
        second = rust.call("aten::sum", first).gradient_with_graph(weights)
        (second_ref,) = torch.autograd.grad(first_ref.sum(), weights_ref)
        assert_matches(second, second_ref)

    def test_meta_double_backward_propagates_shape_and_dtype(self):
        rust = self.rust
        x_ref = torch.empty(2, 3, device="meta", dtype=torch.float64, requires_grad=True)
        y_ref = torch.empty(3, 4, device="meta", dtype=torch.float64, requires_grad=True)
        x, y = map(self.tensor, (x_ref, y_ref))
        result = rust.call("aten::sum", rust.call("aten::matmul", x, y))
        (first_ref,) = torch.autograd.grad((x_ref @ y_ref).sum(), x_ref, create_graph=True)
        first = result.gradient_with_graph(x)
        assert_matches(first, first_ref)
        second = rust.call("aten::sum", first).gradient_with_graph(y)
        (second_ref,) = torch.autograd.grad(first_ref.sum(), y_ref)
        assert_matches(second, second_ref)

    def test_no_grad_transpose_inplace_keeps_existing_nonleaf_history(self):
        rust = self.rust
        for shape in ((2, 2), (2, 3)):
            with self.subTest(shape=shape):
                ref = torch.ones(shape, requires_grad=True)
                leaf = self.tensor(ref)
                base_ref = ref + ref
                base = rust.call("aten::add.Tensor", leaf, leaf)
                with torch.no_grad():
                    base_ref.transpose_(0, 1)
                rust.call("aten::transpose_", base, 0, 1, record_grad=False)
                assert_matches(base, base_ref)
                seed_ref = torch.arange(ref.numel(), dtype=ref.dtype).reshape(base_ref.shape)
                seed = self.tensor(seed_ref)
                if shape[0] == shape[1]:
                    base_ref.backward(seed_ref)
                    base.backward(seed)
                    assert_matches(leaf.grad, ref.grad, gradient_snapshot=True)
                else:
                    with self.assertRaisesRegex(RuntimeError, "invalid gradient"):
                        base_ref.backward(seed_ref)
                    with self.assertRaisesRegex(DispatchError, "invalid gradient shape"):
                        base.backward(seed)

    def test_no_grad_transpose_tracked_leaves_on_cpu_and_meta(self):
        rust = self.rust
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                ref = torch.ones(2, 3, device=device, requires_grad=True)
                leaf = self.tensor(ref)
                with torch.no_grad():
                    sibling_ref = ref[:]
                    ref.transpose_(0, 1)
                sibling = rust.call("aten::slice.Tensor", leaf, 0, None, None, 1, record_grad=False)
                self.assertIs(rust.call("aten::transpose_", leaf, 0, 1, record_grad=False), leaf)
                self.assertTrue(rust.is_leaf(leaf))
                self.assertTrue(leaf.shares_storage(sibling))
                assert_matches(leaf, ref)
                assert_matches(sibling, sibling_ref)
                ref.sum().backward()
                rust.call("aten::sum", leaf).backward()
                assert_matches(leaf.grad, ref.grad, gradient_snapshot=True)

    def test_no_grad_transpose_preserves_old_gradients_and_edge_shapes(self):
        rust = self.rust
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                ref = torch.ones(2, 3, device=device, requires_grad=True)
                leaf = self.tensor(ref)
                old_ref = ref.sum()
                old = rust.call("aten::sum", leaf)
                with torch.no_grad():
                    ref.transpose_(0, 1)
                rust.call("aten::transpose_", leaf, 0, 1, record_grad=False)
                assert_matches(leaf, ref)
                with self.assertRaises(RuntimeError):
                    old_ref.backward()
                with self.assertRaisesRegex(DispatchError, "gradient size must match"):
                    old.backward()
                with self.assertRaisesRegex(RuntimeError, "invalid gradient"):
                    ref.sum().backward()
                with self.assertRaisesRegex(DispatchError, "invalid gradient shape"):
                    rust.call("aten::sum", leaf).backward()

                fresh_ref = torch.ones(2, 3, device=device, requires_grad=True)
                fresh = self.tensor(fresh_ref)
                fresh_ref.sum().backward()
                rust.call("aten::sum", fresh).backward()
                with torch.no_grad():
                    fresh_ref.transpose_(0, 1)
                rust.call("aten::transpose_", fresh, 0, 1, record_grad=False)
                assert_matches(fresh.grad, fresh_ref.grad, gradient_snapshot=True)
                with self.assertRaises(RuntimeError):
                    fresh_ref.sum().backward()
                with self.assertRaisesRegex(DispatchError, "gradient size must match"):
                    rust.call("aten::sum", fresh).backward()


if __name__ == "__main__":
    run_checkpoint(CheckpointTwo, __doc__)
