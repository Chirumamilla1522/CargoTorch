"""CPU and Meta parity for Checkpoint 3 indexing, masks, ordering and shape operations."""

import sys
import unittest
import warnings

import torch

from checkpoint1_parity import ROOT, DispatchError, assert_matches, assert_rust_only, run_checkpoint
from rutorch import Runtime, Tensor

sys.path.insert(0, str(ROOT / "scripts"))
from operator_coverage import CHECKPOINT3_BATCH2_OPERATORS


class CheckpointThreeBatchTwo(unittest.TestCase):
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
        missing = {f"aten::{name}" for name in CHECKPOINT3_BATCH2_OPERATORS} - passed
        if missing:
            raise AssertionError(f"Batch 2 overloads without a successful Rust dispatch: {sorted(missing)}")

    def tensor(self, reference):
        values = [] if reference.is_meta else reference.flatten().tolist()
        handle = self.rust.session.tensor(values, reference.shape, dtype=reference.dtype,
                                          device=reference.device, requires_grad=reference.requires_grad)
        return Tensor(self.rust, handle)

    def matches(self, actual, expected, **kwargs):
        if isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for output, ref in zip(actual, expected):
                self.matches(output, ref, **kwargs)
        else:
            assert_matches(actual._handle, expected, **kwargs)

    def test_advanced_indices_broadcast_and_accumulating_writes(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                source_ref = torch.arange(24., device=device).reshape(3, 2, 4)
                row_ref = torch.tensor([[0], [-1]], device=device, dtype=torch.int64)
                col_ref = torch.tensor([0, 3], device=device, dtype=torch.int64)
                source, row, col = map(self.tensor, (source_ref, row_ref, col_ref))
                self.matches(source[row, :, col], source_ref[row_ref, :, col_ref])
                self.matches(source[:, 1, col], source_ref[:, 1, col_ref])

                target_ref = torch.zeros(3, device=device)
                index_ref = torch.tensor([0, 0, 2], device=device, dtype=torch.int64)
                values_ref = torch.tensor([2., 3., 5.], device=device)
                target, index, values = map(self.tensor, (target_ref, index_ref, values_ref))
                self.matches(target.index_put((index,), values, accumulate=True),
                             target_ref.index_put((index_ref,), values_ref, accumulate=True))
                self.assertIs(target.index_put_((index,), values, accumulate=True), target)
                target_ref.index_put_((index_ref,), values_ref, accumulate=True)
                self.matches(target, target_ref)
        mask_ref = torch.tensor([True, False, True])
        expected = torch.tensor([1., 2., 3.])
        actual = self.tensor(expected)
        mask = self.tensor(mask_ref)
        self.matches(actual[mask], expected[mask_ref])
        actual[mask] = 9.
        expected[mask_ref] = 9.
        self.matches(actual, expected)

    def test_flat_indexing_and_dimension_selection(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                source_ref = torch.arange(12., device=device).reshape(3, 4).T
                source = self.tensor(torch.arange(12., device=device).reshape(3, 4)).T
                flat_ref = torch.tensor([-1, 0, -1], device=device, dtype=torch.int64)
                flat = self.tensor(flat_ref)
                self.matches(source.take(flat), torch.take(source_ref, flat_ref))
                row_ref = torch.tensor([3, 1, 1], device=device, dtype=torch.int64)
                self.matches(source.index_select(0, self.tensor(row_ref)),
                             source_ref.index_select(0, row_ref))
                gather_ref = torch.tensor([[1], [0], [2], [1]], device=device, dtype=torch.int64)
                self.matches(source.take_along_dim(self.tensor(gather_ref), 1),
                             torch.take_along_dim(source_ref, gather_ref, 1))
                with self.assertRaisesRegex(RuntimeError, "view size is not compatible"):
                    torch.take_along_dim(source_ref, flat_ref.abs())
                with self.assertRaisesRegex(DispatchError, "view shape is incompatible"):
                    source.take_along_dim(self.tensor(flat_ref.abs()))
                self.matches(source.reshape(-1).take_along_dim(self.tensor(flat_ref.abs())),
                             torch.take_along_dim(source_ref.reshape(-1), flat_ref.abs()))
                if device == "cpu":
                    updates_ref = torch.tensor([1., 3., 5.])
                    updates = self.tensor(updates_ref)
                    self.matches(source.put(flat, updates, accumulate=True),
                                 torch.ops.aten.put.default(source_ref, flat_ref, updates_ref, True))
                    self.assertIs(source.put_(flat, updates, accumulate=True), source)
                    source_ref.put_(flat_ref, updates_ref, accumulate=True)
                    self.matches(source, source_ref)

    def test_gather_and_scatter_add_backpropagate_repeated_indices(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                input_ref = torch.tensor([[1., 2., 3.], [4., 5., 6.]],
                                         device=device, requires_grad=True)
                index_ref = torch.tensor([[0, 0, 2], [1, 1, 0]], dtype=torch.int64, device=device)
                input_tensor, index = map(self.tensor, (input_ref, index_ref))
                gathered_ref = input_ref.gather(1, index_ref)
                gathered = input_tensor.gather(1, index)
                self.matches(gathered, gathered_ref)
                gathered.sum().backward()
                gathered_ref.sum().backward()
                self.matches(input_tensor.grad, input_ref.grad, gradient_snapshot=True)

                target_ref = torch.ones(2, 4, device=device)
                source_ref = torch.tensor([[2., 3., 5.], [7., 11., 13.]],
                                          device=device, requires_grad=True)
                target, source = map(self.tensor, (target_ref, source_ref))
                scattered = target.scatter_add(1, index, source)
                scattered_ref = target_ref.scatter_add(1, index_ref, source_ref)
                self.matches(scattered, scattered_ref)
                scattered.sum().backward()
                scattered_ref.sum().backward()
                self.matches(source.grad, source_ref.grad, gradient_snapshot=True)
                unique_ref = torch.tensor([[0, 2, 3], [3, 1, 0]], dtype=torch.int64, device=device)
                unique = self.tensor(unique_ref)
                self.matches(target.scatter(1, unique, source), target_ref.scatter(1, unique_ref, source_ref))
                self.matches(target.scatter(1, unique, -2.0), target_ref.scatter(1, unique_ref, -2.0))

    def test_flattened_take_along_dim_preserves_view_backward(self):
        base_ref = torch.arange(12., requires_grad=True)
        base = self.tensor(base_ref)
        input_ref = base_ref.reshape(3, 4).T
        value = base.reshape(3, 4).T
        indices_ref = torch.tensor([[0, 1], [4, 4]], dtype=torch.int64).T
        indices = self.rust.tensor([[0, 1], [4, 4]], dtype=self.rust.int64).T
        took = value.reshape(-1).take_along_dim(indices.reshape(-1))
        reference = torch.take_along_dim(input_ref.reshape(-1), indices_ref.reshape(-1))
        self.matches(took, reference)
        took.sum().backward()
        reference.sum().backward()
        self.matches(base.grad, base_ref.grad, gradient_snapshot=True)

    def test_indexed_updates_and_reductions(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                dest_ref = torch.tensor([10., 20., 30., 40.], device=device)
                values_ref = torch.tensor([2., 7., 11.], device=device)
                repeated_ref = torch.tensor([0, 0, 2], dtype=torch.int64, device=device)
                unique_ref = torch.tensor([3, 1, 0], dtype=torch.int64, device=device)
                dest, values, repeated, unique = map(self.tensor, (dest_ref, values_ref, repeated_ref, unique_ref))
                self.matches(dest.index_add(0, repeated, values, alpha=2),
                             dest_ref.index_add(0, repeated_ref, values_ref, alpha=2))
                self.matches(dest.index_copy(0, unique, values),
                             dest_ref.index_copy(0, unique_ref, values_ref))
                self.matches(dest.index_fill(0, unique, -5), dest_ref.index_fill(0, unique_ref, -5))
                for include in (True, False):
                    self.matches(dest.scatter_reduce(0, repeated, values, "amax", include_self=include),
                                 dest_ref.scatter_reduce(0, repeated_ref, values_ref, "amax", include_self=include))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        expected = dest_ref.index_reduce(0, repeated_ref, values_ref, "prod", include_self=include)
                    self.matches(dest.index_reduce(0, repeated, values, "prod", include_self=include), expected)
                alias_ref = dest_ref[::2]
                alias = dest[::2]
                self.assertIs(dest.scatter_reduce_(0, repeated, values, "mean", include_self=False), dest)
                dest_ref.scatter_reduce_(0, repeated_ref, values_ref, "mean", include_self=False)
                self.matches(dest, dest_ref)
                self.matches(alias, alias_ref)

    def test_where_masked_fill_and_masked_scatter(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                mask_ref = torch.tensor([[True, False, True]], device=device)
                left_ref = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device=device, requires_grad=True)
                right_ref = torch.tensor([9., 8., 7.], dtype=torch.float64, device=device)
                fill_ref = torch.tensor(-2., device=device, requires_grad=True)
                mask, left, right, fill = map(self.tensor, (mask_ref, left_ref, right_ref, fill_ref))
                for actual_choices, reference_choices in (
                    ((left, right), (left_ref, right_ref)),
                    ((left, 2), (left_ref, 2)),
                    ((-1, right), (-1, right_ref)),
                    ((-1, 2.), (-1, 2.)),
                ):
                    self.matches(self.rust.where(mask, *actual_choices),
                                 torch.where(mask_ref, *reference_choices))
                self.matches(left.masked_fill(mask, -3), left_ref.masked_fill(mask_ref, -3))
                result = left.masked_fill(mask, fill)
                result_ref = left_ref.masked_fill(mask_ref, fill_ref)
                self.matches(result, result_ref)
                result.sum().backward()
                result_ref.sum().backward()
                self.matches(left.grad, left_ref.grad, gradient_snapshot=True)
                self.matches(fill.grad, fill_ref.grad, gradient_snapshot=True)

                data_ref = torch.arange(6., device=device).reshape(2, 3)
                source_ref = torch.tensor([20., 30., 40., 50.], device=device)
                data, source = map(self.tensor, (data_ref, source_ref))
                self.matches(data.masked_scatter(mask, source), data_ref.masked_scatter(mask_ref, source_ref))
                self.assertIs(data.masked_fill_(mask, 4), data)
                data_ref.masked_fill_(mask_ref, 4)
                self.matches(data, data_ref)
                self.assertIs(data.masked_scatter_(mask, source), data)
                data_ref.masked_scatter_(mask_ref, source_ref)
                self.matches(data, data_ref)

    def test_mask_coordinates_and_data_dependent_meta_rejections(self):
        reference = torch.tensor([[0., -2., 0.], [1., 0., 3.]])
        value = self.tensor(reference)
        mask = value.ne(0)
        self.matches(value.masked_select(mask), reference.masked_select(reference.ne(0)))
        self.matches(value.nonzero(), reference.nonzero())
        self.matches(self.rust.call("argwhere", value), torch.argwhere(reference))
        self.matches(self.rust.where(mask), torch.where(reference.ne(0)))
        self.matches(value.nonzero_static(size=5, fill_value=-3),
                     torch.ops.aten.nonzero_static.default(reference, size=5, fill_value=-3))

        meta = self.rust.ones(2, 3, device="meta")
        ref_meta = torch.ones(2, 3, device="meta")
        self.matches(meta.nonzero_static(size=5, fill_value=-3),
                     torch.ops.aten.nonzero_static.default(ref_meta, size=5, fill_value=-3))
        for rust_op, torch_op in (
            (lambda: meta.masked_select(meta.ne(0)), lambda: ref_meta.masked_select(ref_meta.ne(0))),
            (meta.nonzero, ref_meta.nonzero),
            (lambda: self.rust.where(meta.ne(0)), lambda: torch.where(ref_meta.ne(0))),
        ):
            with self.assertRaises(NotImplementedError):
                torch_op()
            with self.assertRaisesRegex(DispatchError, "meta tensor"):
                rust_op()

    def test_ordering_pairs_preserve_stable_ties_and_index_dtype(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                tied_ref = torch.tensor([[2., 1., 2., 1.], [4., 4., 2., 1.]], device=device)
                tied = self.tensor(tied_ref)
                self.matches(tied.sort(stable=True, descending=True),
                             tied_ref.sort(stable=True, descending=True))
                self.matches(tied.argsort(stable=True), tied_ref.argsort(stable=True))
                distinct_ref = torch.tensor([[2., 1., 3., 6.], [5., 4., 8., 7.]], device=device).T
                distinct = self.tensor(torch.tensor([[2., 1., 3., 6.], [5., 4., 8., 7.]], device=device)).T
                self.matches(distinct.sort(0), distinct_ref.sort(0))
                self.matches(distinct.argsort(0), distinct_ref.argsort(0))
                self.matches(distinct.topk(2, dim=0), distinct_ref.topk(2, dim=0))
                self.matches(distinct.kthvalue(2, dim=0, keepdim=True),
                             distinct_ref.kthvalue(2, dim=0, keepdim=True))
                self.matches(self.rust.call("msort", distinct), torch.msort(distinct_ref))

    def test_medians_and_cumulative_ordering(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                reference = torch.tensor([[2., 1., 5.], [7., float("nan"), 3.]], device=device)
                value = self.tensor(reference)
                self.matches(value.median(), reference.median(), equal_nan=True)
                self.matches(value.median(-1, keepdim=True), reference.median(-1, keepdim=True), equal_nan=True)
                self.matches(value.nanmedian(), reference.nanmedian(), equal_nan=True)
                self.matches(value.nanmedian(-1), reference.nanmedian(-1), equal_nan=True)
                scan_ref = torch.tensor([[2., 2., 1., 1., 3.], [1., 4., 4., 2., 5.]], device=device)
                scan = self.tensor(scan_ref)
                for name in ("cummax", "cummin", "cumsum", "cumprod", "logcumsumexp"):
                    with self.subTest(operation=name):
                        self.matches(getattr(scan, name)(-1), getattr(scan_ref, name)(-1))

    def test_shape_views_alias_copy_and_accumulate_overlapping_reads(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                ref = torch.arange(6., device=device).requires_grad_()
                base = self.tensor(ref)
                view_ref = ref.as_strided((3, 3), (1, 1), 1)
                view = base.as_strided((3, 3), (1, 1), 1)
                self.assertTrue(view.shares_storage(base))
                self.matches(view, view_ref)
                view.sum().backward()
                view_ref.sum().backward()
                self.matches(base.grad, ref.grad, gradient_snapshot=True)
                array_ref = torch.arange(12., device=device).reshape(1, 3, 1, 4)
                array = self.tensor(array_ref)
                self.matches(array.narrow(-1, 1, 2), array_ref.narrow(-1, 1, 2))
                self.matches(array.squeeze(), array_ref.squeeze())
                self.matches(array.squeeze(0), array_ref.squeeze(0))
                self.matches(array.squeeze((0, 2)), array_ref.squeeze((0, 2)))
                squeezed_ref = array_ref.squeeze()
                squeezed = array.squeeze()
                self.matches(squeezed.diagonal(1), squeezed_ref.diagonal(1))
                self.matches(squeezed.unfold(1, 2, 1), squeezed_ref.unfold(1, 2, 1))
                self.matches(array.movedim((1, 3), (3, 0)), array_ref.movedim((1, 3), (3, 0)))
                packed = squeezed.T.flatten()
                self.assertFalse(packed.shares_storage(array))
                self.matches(packed, squeezed_ref.T.flatten())

    def test_split_and_join_shapes_and_empty_result_lists(self):
        for device in ("cpu", "meta"):
            with self.subTest(device=device):
                reference = torch.arange(12., device=device).reshape(3, 4)
                value = self.tensor(reference)
                self.matches(value.chunk(3, dim=1), reference.chunk(3, dim=1))
                self.matches(value.split(2, dim=1), reference.split(2, dim=1))
                self.matches(value.split((1, 0, 3), dim=1), reference.split((1, 0, 3), dim=1))
                self.matches(value.tensor_split(5, dim=1), reference.tensor_split(5, dim=1))
                self.matches(value.tensor_split((1, 3), dim=1), reference.tensor_split((1, 3), dim=1))
                self.matches(value.unbind(0), reference.unbind(0))
                self.assertTrue(all(part.shares_storage(value) for part in value.split(2, dim=1)))
                self.matches(self.rust.cat(value.split(2, dim=1), dim=1),
                             torch.cat(reference.split(2, dim=1), dim=1))
                self.matches(self.rust.stack(value.unbind(0), dim=0),
                             torch.stack(reference.unbind(0), dim=0))
                self.matches(self.rust.empty(0, 2, device=device).unbind(0),
                             torch.empty(0, 2, device=device).unbind(0))

    def test_bounds_and_overlapping_writes_are_rejected(self):
        reference = torch.ones(2, 3)
        value = self.tensor(reference)
        bad_ref = torch.tensor([[3], [0]], dtype=torch.int64)
        bad = self.tensor(bad_ref)
        with self.assertRaises(RuntimeError):
            reference.gather(1, bad_ref)
        with self.assertRaisesRegex(DispatchError, "out of (bounds|range)"):
            value.gather(1, bad)
        seed_ref = torch.ones(1, 3)
        seed = self.tensor(seed_ref)
        zero_ref = torch.zeros(2, 3, dtype=torch.int64)
        zero = self.tensor(zero_ref)
        with self.assertRaisesRegex(RuntimeError, "single memory location"):
            seed_ref.expand(2, 3).scatter_reduce_(1, zero_ref, reference, "sum")
        with self.assertRaisesRegex(DispatchError, "same storage position"):
            seed.expand(2, 3).scatter_reduce_(1, zero, value, "sum")
        self.matches(seed, seed_ref)


if __name__ == "__main__":
    run_checkpoint(CheckpointThreeBatchTwo, __doc__)
