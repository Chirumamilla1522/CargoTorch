"""Generate PyTorch forward and backward references, then exercise the Rust operators."""

import os
from pathlib import Path
import subprocess
import tempfile

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


def record(fixtures, name, operator, *, layout=False, **inputs):
    inputs = {key: value.detach().requires_grad_() for key, value in inputs.items()}
    output = operator(**inputs)
    if layout:
        fixtures[f"{name}.strides"] = torch.tensor(output.stride(), dtype=torch.int64)
        fixtures[f"{name}.offset"] = torch.tensor(output.storage_offset())
    upstream = torch.randn_like(output)
    output.backward(upstream)
    tensors = {"output": output, "upstream": upstream}
    tensors.update(inputs)
    tensors.update({f"{key}_grad": value.grad for key, value in inputs.items()})
    for key, value in tensors.items():
        fixtures[f"{name}.{key}"] = value.detach().contiguous().clone()


def main():
    torch.manual_seed(1729)
    torch.set_num_threads(1)
    fixtures = {}
    products = {
        "dot": ((3,), (3,)),
        "matrix_vector": ((2, 3), (3,)),
        "vector_batched": ((3,), (4, 3, 2)),
        "broadcast_matmul": ((2, 1, 3, 4), (1, 5, 4, 2)),
        "empty_batch_matmul": ((0, 2, 3), (1, 3, 4)),
        "zero_inner_matmul": ((2, 0), (0, 3)),
    }
    for name, (a, b) in products.items():
        record(fixtures, name, torch.matmul, input=torch.randn(a), other=torch.randn(b))

    record(
        fixtures,
        "grouped_conv",
        lambda input, weight, bias: F.conv2d(
            input, weight, bias, stride=(2, 1), padding=(1, 2), dilation=(2, 2), groups=2
        ),
        input=torch.randn(2, 4, 6, 7),
        weight=torch.randn(4, 2, 2, 3),
        bias=torch.randn(4),
    )
    record(
        fixtures,
        "conv_chw",
        F.conv2d,
        input=torch.randn(2, 4, 5),
        weight=torch.randn(3, 2, 2, 2),
    )
    record(
        fixtures,
        "empty_conv",
        F.conv2d,
        input=torch.randn(0, 2, 4, 5),
        weight=torch.randn(3, 2, 2, 2),
        bias=torch.randn(3),
    )
    record(
        fixtures,
        "pool_ceil",
        lambda input: F.max_pool2d(
            input, (2, 3), stride=(2, 2), padding=(1, 1), dilation=(2, 1), ceil_mode=True
        ),
        input=torch.randn(2, 2, 8, 7),
    )
    record(
        fixtures,
        "pool_ties",
        lambda input: F.max_pool2d(input, (2, 2), stride=1),
        input=torch.tensor([[[2.0, 2.0, float("nan")], [2.0, 2.0, float("nan")]]]),
    )

    record(fixtures, "div", torch.div, input=torch.randn(2, 1, 3), other=torch.rand(4, 1) + 0.3)
    record(fixtures, "permute", lambda input: input.permute(2, -3, 1), input=torch.randn(2, 3, 4))
    record(fixtures, "transpose", lambda input: input.transpose(-3, -1), input=torch.randn(2, 3, 4))
    record(fixtures, "sum_dim", lambda input: input.sum(dim=-2, keepdim=True), input=torch.randn(2, 3, 4))
    record(fixtures, "mean_dim", lambda input: input.mean(dim=1), input=torch.randn(2, 3, 4))
    record(fixtures, "empty_mean", lambda input: input.mean(dim=1), input=torch.empty(2, 0, 4))
    record(fixtures, "softmax", lambda input: input.softmax(dim=1), input=10000 + torch.randn(2, 3, 4))
    record(fixtures, "log_softmax", lambda input: input.log_softmax(dim=-1), input=torch.randn(2, 3, 4))
    for operator in (torch.exp, torch.log, torch.sigmoid, torch.tanh):
        record(fixtures, operator.__name__, operator, input=torch.rand(3, 5) + 0.2)

    record(
        fixtures, "gelu_tanh", lambda input: F.gelu(input, approximate="tanh"),
        input=torch.randn(3, 4, 5) * 3,
    )
    record(
        fixtures, "embedding", lambda input: F.embedding(
            torch.tensor([[0, 2, 2], [3, 1, 0]]), input, padding_idx=0
        ),
        input=torch.randn(4, 5),
    )
    record(
        fixtures, "layer_norm", lambda input, weight, bias: F.layer_norm(
            input, (3, 4), weight, bias, eps=1e-4
        ),
        input=torch.randn(2, 3, 4), weight=torch.randn(3, 4), bias=torch.randn(3, 4),
    )
    record(
        fixtures, "norm_no_affine", lambda input: F.layer_norm(input, (4,)),
        input=torch.randn(2, 3, 4),
    )

    gather_index = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int64)
    fixtures["gather.index"] = gather_index
    record(fixtures, "gather", lambda input: input.gather(-2, gather_index), input=torch.randn(3, 4))

    empty_index = torch.empty((0, 2, 4), dtype=torch.int64)
    fixtures["empty_gather.index"] = empty_index
    record(fixtures, "empty_gather", lambda input: input.gather(0, empty_index), input=torch.randn(2, 4))

    mask = torch.tensor([[[True, False, True]], [[False, False, True]]], dtype=torch.bool)
    fixtures["masked_fill.mask"] = mask
    record(
        fixtures, "masked_fill", lambda input: input.masked_fill(mask, float("-inf")),
        input=torch.randn(1, 4, 3),
    )

    embedding_index = torch.tensor([[0, 3, 3], [1, 2, 1]], dtype=torch.int64)
    fixtures["typed_embedding.index"] = embedding_index
    record(
        fixtures, "typed_embedding", lambda input: F.embedding(embedding_index, input, padding_idx=-1),
        input=torch.randn(4, 5),
    )
    record(
        fixtures, "strided_view",
        lambda input: input[1:, -6::2].select(0, -1).view(1, -1),
        layout=True, input=torch.randn(3, 8),
    )
    record(
        fixtures, "expanded_view",
        lambda input: input.expand(2, -1, 4).permute(1, 0, 2),
        layout=True, input=torch.randn(3, 1),
    )
    record(
        fixtures, "reshape_strided",
        lambda input: input[:, 1:].transpose(0, 1).reshape(-1),
        layout=True, input=torch.randn(3, 4),
    )
    record(
        fixtures, "contiguous_strided", lambda input: input.T.contiguous(),
        layout=True, input=torch.randn(2, 5),
    )
    record(
        fixtures, "view_chain_matmul",
        lambda input, other: input[:, 1::2].T @ other.T,
        input=torch.randn(3, 6), other=torch.randn(5, 3),
    )
    record(
        fixtures, "strided_relu_exp", lambda input: input[:, 1::2].T.relu().exp(),
        input=torch.randn(3, 6),
    )
    record(
        fixtures, "overlapping_as_strided",
        lambda input: input.expand(3, 4).as_strided((2, 3), (1, 1)),
        layout=True, input=torch.randn(1, 4),
    )
    record(
        fixtures, "as_strided_outside_parent",
        lambda input: input[2:4].as_strided((4,), (1,), storage_offset=0),
        layout=True, input=torch.randn(6),
    )
    record(
        fixtures, "strided_unfold", lambda input: input.T.unfold(-1, 3, 1),
        layout=True, input=torch.randn(5, 2),
    )
    record(
        fixtures, "strided_diagonal", lambda input: input.diagonal(-1, 1, -1),
        layout=True, input=torch.randn(2, 4, 3),
    )
    record(
        fixtures, "strided_narrow", lambda input: input.T.narrow(0, -3, 2),
        layout=True, input=torch.randn(3, 5),
    )
    record(
        fixtures, "squeeze_unsqueeze", lambda input: input.T.unsqueeze(-2).squeeze(1).squeeze(),
        layout=True, input=torch.randn(1, 5),
    )
    record(
        fixtures, "flatten_strided", lambda input: input.transpose(0, 2).flatten(1, -1),
        layout=True, input=torch.randn(3, 2, 5),
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pytorch.safetensors"
        save_file(fixtures, path)
        roundtrip = Path(directory) / "rust.safetensors"
        project = Path(__file__).resolve().parents[1]
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "operators",
             "pytorch_forward_and_backward", "--", "--ignored"],
            cwd=project,
            env={
                **os.environ,
                "RUTORCH_OPERATOR_FIXTURES": str(path),
                "RUTORCH_TYPED_ROUNDTRIP": str(roundtrip),
            },
            check=True,
        )
        decoded = load_file(roundtrip)
        torch.testing.assert_close(decoded["indices"], gather_index)
        torch.testing.assert_close(decoded["mask"], mask)
        torch.testing.assert_close(decoded["values"], fixtures["gather.input"])
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.endswith('.output') for key in fixtures)} operator cases")


if __name__ == "__main__":
    main()
