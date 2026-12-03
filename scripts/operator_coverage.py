"""Inventory native ATen overloads declared by the pinned PyTorch wheel."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import torch
import torchgen
from torchgen.gen import parse_native_yaml

TARGET_VERSION = "2.9.0"
# A mapped row is partial until it covers the full reference schema contract.
# CPU F32 is the common denominator. The notes identify additional constraints.
MAPPED = {
    "add.Tensor": ("Tensor::add", "Default alpha"),
    "sub.Tensor": ("Tensor::sub", "Default alpha"),
    "mul.Tensor": ("Tensor::mul", ""),
    "div.Tensor": ("Tensor::div", ""),
    "detach": ("Tensor::detach", "Immutable storage"),
    "exp": ("Tensor::exp", ""),
    "log": ("Tensor::log", ""),
    "sigmoid": ("Tensor::sigmoid", ""),
    "tanh": ("Tensor::tanh", ""),
    "gelu": ("Tensor::gelu_tanh", "Tanh approximation only"),
    "embedding": ("Tensor::embedding_indices", "I64 index tensor and dense gradients"),
    "gather": ("Tensor::gather", "I64 index tensor and dense gradients"),
    "masked_fill.Scalar": ("Tensor::masked_fill", "Broadcasting BOOL mask and F32 scalar"),
    "layer_norm": ("Tensor::layer_norm", "Trailing normalized shape and finite nonnegative epsilon"),
    "relu": ("Tensor::relu", ""),
    "sum": ("Tensor::sum", "Default dtype"),
    "sum.dim_IntList": ("Tensor::sum_dim", "Single axis and default dtype"),
    "mean": ("Tensor::mean", "Default dtype"),
    "mean.dim": ("Tensor::mean_dim", "Single axis and default dtype"),
    "softmax.int": ("Tensor::softmax", "Default dtype"),
    "log_softmax.int": ("Tensor::log_softmax", "Default dtype"),
    "reshape": ("Tensor::reshape", "Contiguous storage and explicit sizes"),
    "permute": ("Tensor::permute", "Contiguous copy"),
    "transpose.int": ("Tensor::transpose", "Contiguous copy"),
    "matmul": ("Tensor::matmul", "Contiguous operands"),
    "linear": ("nn::Linear::forward", "Contiguous operands"),
    "conv2d": ("Tensor::conv2d", "CHW/NCHW and numeric symmetric padding"),
    "max_pool2d": ("Tensor::max_pool2d", "CHW/NCHW float tensors; values only"),
    "cross_entropy_loss": ("Tensor::cross_entropy", "Rank 1/2, integer labels, unweighted mean"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="write a row for every native overload")
    args = parser.parse_args()
    if torch.__version__.split("+", 1)[0] != TARGET_VERSION:
        parser.error(f"expected PyTorch {TARGET_VERSION}, found {torch.__version__}")

    root = Path(torchgen.__file__).parent / "packaged" / "ATen" / "native"
    native = parse_native_yaml(
        str(root / "native_functions.yaml"), str(root / "tags.yaml"), skip_native_fns_gen=True
    )
    names = sorted({str(entry.func.name) for entry in native.native_functions})
    unknown = set(MAPPED).difference(names)
    if unknown:
        raise ValueError(f"Coverage entries missing from upstream: {sorted(unknown)}")

    rows = []
    for operator in names:
        if operator in MAPPED:
            api, note = MAPPED[operator]
            detail = "Contiguous CPU F32 values" + (f". {note}" if note else "")
            rows.append((f"aten::{operator}", "partial", api, detail))
        else:
            rows.append((f"aten::{operator}", "unmapped", "", ""))
    counts = Counter(status for _, status, _, _ in rows)
    print(
        f"PyTorch {TARGET_VERSION}: {len(rows)} native overloads. "
        f"{counts['partial']} partially mapped; {counts['unmapped']} unmapped."
    )
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("operator", "status", "rutorch_api", "scope"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
