"""Run the first dispatcher slice against the pinned PyTorch reference."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from checkpoint1 import DispatchError, Session


def assert_matches(tensor, reference, *, gradient_snapshot=False, equal_nan=False):
    state = tensor.inspect()
    assert tensor.dtype == str(reference.dtype).removeprefix("torch.")
    assert tensor.device == reference.device.type
    if reference.is_meta:
        assert state.values == ()
    else:
        actual = torch.tensor(state.values, dtype=reference.dtype).reshape(state.shape)
        torch.testing.assert_close(actual, reference.detach(), equal_nan=equal_nan)
    assert state.shape == tuple(reference.shape)
    assert state.strides == reference.stride()
    assert state.offset == reference.storage_offset()
    assert state.version == (0 if gradient_snapshot else reference._version)
    assert state.requires_grad == reference.requires_grad
    assert state.is_contiguous == reference.is_contiguous()
    assert state.is_conj == reference.is_conj()


def assert_rust_only(trace):
    if not trace or any(entry["implementation"] != "rust" for entry in trace):
        raise AssertionError("the workload did not run exclusively through Rust")


class CheckpointOne(unittest.TestCase):
    traces = {}

    def test_generated_schemas_are_complete_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            for suffix in ("first", "second"):
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/operator_coverage.py"),
                     "--manifest", str(output / f"{suffix}.json"),
                     "--dispatcher", str(output / f"{suffix}.rs"),
                     "--csv", str(output / f"{suffix}.csv")],
                    check=True,
                )
            for extension in ("json", "rs", "csv"):
                self.assertEqual((output / f"first.{extension}").read_bytes(),
                                 (output / f"second.{extension}").read_bytes())
            self.assertEqual((output / "first.rs").read_bytes(),
                             (ROOT / "examples/checkpoint1/registry.rs").read_bytes())
            manifest = json.loads((output / "first.json").read_bytes())
            self.assertEqual(manifest["pytorch_version"], "2.9.0")
            schemas = {schema["id"]: schema for schema in manifest["operators"]}
            self.assertEqual(len(schemas), 2658)
            self.assertEqual(len(schemas), len(manifest["operators"]))
            with (output / "first.csv").open(newline="", encoding="utf-8") as stream:
                self.assertEqual(set(schemas), {row["operator"] for row in csv.DictReader(stream)})
            self.assertEqual(schemas["aten::add.Tensor"]["arguments"][-1]["default"], "1")
            destination = schemas["aten::copy_"]["arguments"][0]
            self.assertTrue(destination["writes"])
            self.assertEqual(destination["alias"], schemas["aten::copy_"]["returns"][0]["alias"])
            self.assertTrue(schemas["aten::transpose.int"]["returns"][0]["alias"])

    def test_forward_backward_and_view_metadata(self):
        with Session(self.executable) as rust:
            x = rust.tensor([1., 2., 3., 4., 5., 6.], (2, 3), requires_grad=True)
            y = rust.tensor([2., -1., 3., 0., 4., -2.], (2, 3), requires_grad=True)
            xt = torch.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
            yt = torch.tensor([[2., -1., 3.], [0., 4., -2.]], requires_grad=True)
            transposed = rust.call("aten::transpose.int", x, 0, 1)
            transposed_ref = torch.ops.aten.transpose.int(xt, 0, 1)
            assert_matches(transposed, transposed_ref)
            added = rust.call("aten::add.Tensor", x, y, 2.0)
            added_ref = torch.ops.aten.add.Tensor(xt, yt, alpha=2.0)
            assert_matches(added, added_ref)
            product = rust.call("aten::matmul", added, transposed)
            product_ref = torch.ops.aten.matmul(added_ref, transposed_ref)
            assert_matches(product, product_ref)
            loss = rust.call("aten::sum", product)
            loss_ref = torch.ops.aten.sum.default(product_ref)
            assert_matches(loss, loss_ref)
            loss.backward()
            loss_ref.backward()
            assert_matches(x.grad, xt.grad, gradient_snapshot=True)
            assert_matches(y.grad, yt.grad, gradient_snapshot=True)
            assert_rust_only(rust.trace)
            self.traces["forward_backward"] = rust.trace

    def test_shared_storage_and_saved_mutation_error(self):
        with Session(self.executable) as rust:
            x = rust.tensor([1., 2., 3., 4.], (2, 2), requires_grad=True)
            xt = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
            view = rust.call("aten::transpose.int", x, 0, 1)
            view_ref = xt.transpose(0, 1)
            rhs = rust.tensor([5., 6., 7., 8.], (2, 2), requires_grad=True)
            rhs_ref = torch.tensor([[5., 6.], [7., 8.]], requires_grad=True)
            loss = rust.call("aten::sum", rust.call("aten::matmul", rhs, x))
            loss_ref = (rhs_ref @ xt).sum()
            self.assertIs(rust.call("aten::copy_", view, rhs, record_grad=False), view)
            with torch.no_grad():
                view_ref.copy_(rhs_ref)
            assert_matches(x, xt)
            assert_matches(view, view_ref)
            self.assertEqual(x.inspect().version, 1)
            with self.assertRaisesRegex(DispatchError, "modified in place"):
                loss.backward()
            with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                loss_ref.backward()
            assert_rust_only(rust.trace)
            self.traces["alias_and_mutation"] = rust.trace

    def test_unknown_and_runtime_errors_stay_visible(self):
        with Session(self.executable, allow_fallback=True) as rust:
            x = rust.tensor([1., 2.], (2,))
            with self.assertRaisesRegex(DispatchError, "dimension"):
                rust.call("aten::transpose.int", x, 0, 9)
            self.assertEqual(rust.trace[-1]["implementation"], "rust")
            with self.assertRaisesRegex(DispatchError, "outside the checkpoint fallback scope"):
                rust.call("aten::unknown", x)
            self.assertEqual(rust.trace[-1]["status"], "blocked")
            self.traces["invalid_calls"] = rust.trace

    def test_fallback_is_observable_and_rejected_in_rust_only(self):
        with Session(self.executable, allow_fallback=True) as mixed:
            x = mixed.tensor([2., -3.], (2,))
            actual = mixed.call("aten::neg", x)
            assert_matches(actual, torch.ops.aten.neg.default(torch.tensor([2., -3.])))
            self.assertEqual(mixed.trace[-1]["implementation"], "libtorch")
            with self.assertRaises(AssertionError):
                assert_rust_only(mixed.trace)
            tracked = mixed.tensor([1.], (1,), requires_grad=True)
            with self.assertRaisesRegex(DispatchError, "untracked"):
                mixed.call("aten::neg", tracked)
            offset_view = mixed.call("aten::slice.Tensor", x, 0, 1, None, 1)
            snapshot = mixed.call("aten::neg", offset_view)
            assert_matches(snapshot, torch.tensor([3.]))
            self.assertFalse(snapshot.shares_storage(x))
            self.assertEqual(snapshot.inspect().offset, 0)
            expanded = mixed.call("aten::expand", offset_view, (2,))
            with self.assertRaisesRegex(DispatchError, "contiguous"):
                mixed.call("aten::neg", expanded)
            self.traces["fallback_enabled"] = mixed.trace
        with Session(self.executable) as rust:
            x = rust.tensor([2., -3.], (2,))
            with self.assertRaisesRegex(DispatchError, "Rust-only mode"):
                rust.call("aten::neg", x)
            self.assertEqual(rust.trace[-1]["status"], "blocked")
            self.traces["fallback_disabled"] = rust.trace

    def test_parity_rejects_a_wrong_value(self):
        with Session(self.executable) as rust:
            output = rust.tensor([1., 2.], (2,))
            with self.assertRaises(AssertionError):
                assert_matches(output, torch.tensor([1., 3.]))


def run_checkpoint(case_type, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--executable", type=Path, default=ROOT / "target/debug/examples/checkpoint1")
    parser.add_argument("--report", type=Path, help="write test results and dispatcher traces as JSON")
    args = parser.parse_args()
    if torch.__version__.split("+", 1)[0] != "2.9.0":
        parser.error("this checkpoint requires PyTorch 2.9.0")

    case_type.executable = args.executable
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(case_type)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        failed = [*result.errors, *result.failures]
        failures = {test.id(): detail for test, detail in failed}
        failed_cases = {getattr(test, "test_case", test).id().rsplit(".", 1)[-1]
                        for test, _ in failed}
        checks = {name: ("failed" if name in failed_cases else "passed")
                  for name in unittest.defaultTestLoader.getTestCaseNames(case_type)}
        args.report.write_text(json.dumps({
            "pytorch_version": torch.__version__,
            "checks": checks,
            "failures": failures,
            "traces": case_type.traces,
        }, indent=2) + "\n", encoding="utf-8")
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    run_checkpoint(CheckpointOne, __doc__)
