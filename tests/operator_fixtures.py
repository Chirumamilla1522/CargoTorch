"""Generate PyTorch forward and backward references, then exercise the Rust operators."""

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings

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


def record_mutation_checks(fixtures):
    base = torch.tensor([[1., -2., 3.], [4., 5., -6.]])
    view = base.T
    view.copy_(torch.tensor([[1.], [-2.], [3.]]))
    view.add_(torch.tensor([2., 3.]), alpha=2)
    view.sub_(torch.tensor([1., 2.]), alpha=3)
    view.mul_(torch.tensor([[2.], [1.], [0.5]]))
    view.div_(torch.tensor(2.))
    view.relu_()
    view[0].detach().fill_(-2.)
    fixtures["inplace.base"] = base.clone()
    fixtures["inplace.version"] = torch.tensor(base._version)
    fixtures["inplace.clone_stride"] = torch.tensor(view.clone().stride())

    checks = (
        ("add_other", torch.add, "other"),
        ("mul_self", torch.mul, "input"),
        ("mul_other", torch.mul, "other"),
        ("div_other", torch.div, "other"),
        ("exp_input", lambda x, _: x.exp(), "input"),
        ("exp_output", lambda x, _: x.exp(), "output"),
        ("log_input", lambda x, _: x.log(), "input"),
        ("relu_input", lambda x, _: x.relu(), "input"),
        ("relu_output", lambda x, _: x.relu(), "output"),
        ("softmax_output", lambda x, _: x.softmax(-1), "output"),
        ("gelu_input", lambda x, _: F.gelu(x, approximate="tanh"), "input"),
        ("gather_input", lambda x, _: x.gather(1, torch.tensor([[0], [1]])), "input"),
        ("matmul_other", torch.matmul, "other"),
        ("layer_norm_input", lambda x, w: F.layer_norm(x, (2, 2), w), "input"),
    )
    for name, operator, changed in checks:
        input = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        other = torch.tensor([[2., 3.], [4., 5.]])
        output = operator(input, other)
        {"input": input, "other": other, "output": output}[changed].detach().zero_()
        try:
            output.sum().backward()
        except RuntimeError as error:
            if "modified by an inplace operation" not in str(error):
                raise
            fixtures[f"mutation.{name}.rejected"] = torch.tensor(True)
        else:
            fixtures[f"mutation.{name}.rejected"] = torch.tensor(False)
            fixtures[f"mutation.{name}.grad"] = input.grad.clone()


def record_dtypes(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16,
              torch.int32, torch.int64, torch.float16, torch.bfloat16,
              torch.float32, torch.float64, torch.complex32,
              torch.complex64, torch.complex128)
    fixtures["dtype.promote"] = torch.tensor(
        [[dtypes.index(torch.promote_types(a, b)) for b in dtypes] for a in dtypes]
    )
    fixtures["dtype.can_cast"] = torch.tensor(
        [[torch.can_cast(a, b) for b in dtypes] for a in dtypes]
    )
    shapes = ((), (1,))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="ComplexHalf support is experimental.*")
        fixtures["dtype.result_type"] = torch.tensor([
            [[dtypes.index(torch.result_type(torch.empty(left, dtype=a), torch.empty(right, dtype=b)))
              for b in dtypes] for a in dtypes]
            for left in shapes for right in shapes
        ])
    payloads = (
        [False, True], [255, 17], [-128, 127], [-32768, 32767],
        [-2147483648, 2147483647], [-2**63, 2**53 + 1],
        None, None, [-0.0, 1.25], [1.000000000001, -1.000000000002],
    )
    for i, (dtype, values) in enumerate(zip(dtypes, payloads)):
        if values is None:
            # Use signed-zero, subnormal and NaN payloads to check the raw bytes.
            payload = 0x7e13 if dtype == torch.float16 else 0x7fc3
            fixtures[f"dtype.payload.{i}"] = torch.tensor(
                [-32768, 1, payload, -1], dtype=torch.int16
            ).view(dtype)
        else:
            fixtures[f"dtype.payload.{i}"] = torch.tensor(values, dtype=dtype)

    left = torch.tensor([[1.25], [-0.75]], dtype=torch.float32, requires_grad=True)
    right = torch.tensor([[0.5, 2.0 + 1e-10]], dtype=torch.float64, requires_grad=True)
    output = ((left * right) + (left.double() * 0.25)).sum()
    output.backward()
    for name, tensor in (
        ("left", left), ("right", right), ("loss", output),
        ("left_grad", left.grad), ("right_grad", right.grad),
    ):
        fixtures[f"dtype.mixed.{name}"] = tensor.detach().clone()

    left = torch.tensor([[1.0 + 1e-9, 2.0], [-1.0, 0.5]], dtype=torch.float64,
                        requires_grad=True)
    right = torch.tensor([1.25, -0.5 + 1e-8], dtype=torch.float64, requires_grad=True)
    output = (left @ right).log_softmax(-1)
    output.backward(torch.tensor([0.25, 0.75], dtype=torch.float64))
    for name, tensor in (
        ("left", left), ("right", right), ("log_probs", output),
        ("left_grad", left.grad), ("right_grad", right.grad),
    ):
        fixtures[f"dtype.f64.{name}"] = tensor.detach().clone()

    inputs = torch.tensor([[[[0.5, 1., 2.], [3., 1., -0.5], [2., 1.5, 0.25]]]],
                          dtype=torch.float64)
    weight = torch.tensor([[[[-0.25, 0.5], [0.5, 0.125 + 1e-8]]]], dtype=torch.float64,
                          requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=0.015, foreach=False)
    computed = F.layer_norm(F.conv2d(inputs, weight), (2, 2)).flatten()
    computed.backward(torch.tensor([0.1, -0.25, 0.5, 0.2], dtype=torch.float64))
    fixtures["dtype.f64_training.inputs"] = inputs
    fixtures["dtype.f64_training.initial"] = weight.detach().clone()
    fixtures["dtype.f64_training.output"] = computed.detach()
    fixtures["dtype.f64_training.grad"] = weight.grad.clone()
    optimizer.step()
    fixtures["dtype.f64_training.updated"] = weight.detach()

    # Shape-rank promotion can narrow the scalar operand even when both are integers.
    for name, left, right, op in (
        ("unsigned_scalar", torch.tensor([255, 1], dtype=torch.uint8), torch.tensor(-2), torch.add),
        ("signed_unsigned", torch.tensor([120, -120], dtype=torch.int8),
         torch.tensor([253, 1], dtype=torch.uint8), torch.add),
        ("integer_div", torch.tensor([3, 1, 0], dtype=torch.int16),
         torch.tensor([2, 0, 0], dtype=torch.int64), torch.div),
        ("bool_or", torch.tensor([True, False]), torch.tensor([False, True]), torch.add),
        ("bool_and", torch.tensor([True, True]), torch.tensor([False, True]), torch.mul),
    ):
        fixtures[f"dtype.binary.{name}.left"] = left
        fixtures[f"dtype.binary.{name}.right"] = right
        fixtures[f"dtype.binary.{name}.expected"] = op(left, right)

    record_reduced_dtypes(fixtures)


def record_reduced_dtypes(fixtures):
    values = (0.0, -0.0, 1 + 2**-11, 1 + 2**-11 + 2**-25, 1 + 2**-8,
              1 + 2**-8 + 2**-25, 2**-25, 2**-25 + 2**-50, 65519.0, 65520.0,
              2.0**-133, 2.0**-134, float("inf"), float("-inf"), float("nan"))
    for src, dtype in (("f32", torch.float32), ("f64", torch.float64)):
        source = torch.tensor(values, dtype=dtype)
        fixtures[f"dtype.cast.{src}"] = source
        for name, low in (("f16", torch.float16), ("bf16", torch.bfloat16)):
            fixtures[f"dtype.cast.{src}.{name}"] = source.to(low)

    lower = torch.tensor([[1.25], [-0.5]], dtype=torch.float16, requires_grad=True)
    upper = torch.tensor([[0.5, -0.25, 1.0]], dtype=torch.bfloat16, requires_grad=True)
    loss = (lower * upper + lower.float() * 0.25).sum()
    loss.backward()
    for name, tensor in (("left", lower), ("right", upper), ("loss", loss),
                         ("left_grad", lower.grad), ("right_grad", upper.grad)):
        fixtures[f"dtype.half_mixed.{name}"] = tensor.detach()

    for name, dtype in (("f16", torch.float16), ("bf16", torch.bfloat16)):
        prefix = f"dtype.{name}.cpu"
        left = (torch.arange(10).float() * 0.17 - 1.5).reshape(2, 5).to(dtype).requires_grad_()
        right = (torch.arange(15).float() * 0.13 - 0.5).reshape(5, 3).to(dtype).requires_grad_()
        product = left @ right
        output = product.log_softmax(-1)
        upstream = torch.tensor([[0.5, -0.25, 0.125], [0.25, 0.5, -0.125]], dtype=dtype)
        output.backward(upstream)
        for label, tensor in (("left", left), ("right", right), ("product", product),
                              ("output", output), ("upstream", upstream),
                              ("left_grad", left.grad), ("right_grad", right.grad)):
            fixtures[f"{prefix}.{label}"] = tensor.detach()

        row = torch.tensor([[4096.0, 1.0, -4096.0, 3.0], [2., 4., 6., 8.]], dtype=dtype)
        fixtures[f"{prefix}.row"] = row
        fixtures[f"{prefix}.mean"] = row.mean(dim=-1)
        fixtures[f"{prefix}.sum"] = row.sum()

        logits = (torch.arange(21).float().sin() * 1.75).reshape(7, 3).to(dtype).requires_grad_()
        optimizer = torch.optim.SGD([logits], lr=0.125, foreach=False)
        loss = F.cross_entropy(logits, torch.tensor([0, 2, 1, 0, 1, 2, 0]))
        loss.backward()
        fixtures[f"{prefix}.logits"] = logits.detach().clone()
        fixtures[f"{prefix}.loss"] = loss.detach()
        fixtures[f"{prefix}.loss_grad"] = logits.grad.clone()
        optimizer.step()
        fixtures[f"{prefix}.sgd"] = logits.detach()

        expanded = torch.tensor(2.0, dtype=dtype, requires_grad=True)
        expanded.expand(4).backward(row[0])
        fixtures[f"{prefix}.expand_grad"] = expanded.grad

        images = fixtures["dtype.f64_training.inputs"].to(dtype)
        kernel = fixtures["dtype.f64_training.initial"].to(dtype).requires_grad_()
        features = F.layer_norm(F.conv2d(images, kernel), (2, 2))
        spatial_grad = torch.tensor([[[[0.1, -0.25], [0.5, 0.2]]]], dtype=dtype)
        features.backward(spatial_grad)
        for label, tensor in (("images", images), ("kernel", kernel), ("features", features),
                              ("spatial_grad", spatial_grad), ("kernel_grad", kernel.grad)):
            fixtures[f"{prefix}.{label}"] = tensor.detach()


def record_complex(fixtures):
    def store(prefix, tensors):
        for name, tensor in tensors.items():
            value = tensor.detach().resolve_conj()
            if value.is_complex():
                value = torch.view_as_real(value)
            fixtures[f"cx.{prefix}.{name}"] = value.contiguous().clone()

    for kind, dtype in (("c64", torch.complex64), ("c128", torch.complex128)):
        a = torch.tensor([[1.25 + 0.5j], [-0.5 - 1.5j]], dtype=dtype,
                         requires_grad=True)
        b = torch.tensor([[2.0 + 0.5j, 0.25 - 1.0j, 1.5 + 0.25j]], dtype=dtype,
                         requires_grad=True)
        output = ((a * b) / (b + (1.0 + 0.125j))).conj()
        upstream = torch.tensor([[1.0 + 0.25j, 0.5 - 0.5j, 0.125 + 0.75j],
                                 [-0.5 - 0.25j, 0.125j, 0.5 + 0.5j]], dtype=dtype)
        output.backward(upstream)
        store(f"{kind}.binary", dict(a=a, b=b, value=output, upstream=upstream,
                                     a_grad=a.grad, b_grad=b.grad))

        a = torch.tensor([[1. + 0.5j, -1j, 0.25 - 0.5j],
                          [1j, -1.5 + 0.5j, 0.5 + 0.75j]], dtype=dtype, requires_grad=True)
        b = torch.tensor([[0.75 - 0.5j, 1. + 0.25j], [0.25j, -0.5 - 1.j]], dtype=dtype,
                         requires_grad=True)
        output = a.conj().T @ b
        upstream = torch.tensor([[0.25 + 1j, -0.5 - 0.5j], [2j, 1. + 0.5j],
                                 [1. + 0.25j, -0.25 + 0.5j]], dtype=dtype)
        output.backward(upstream)
        store(f"{kind}.matmul", dict(a=a, b=b, value=output, upstream=upstream,
                                     a_grad=a.grad, b_grad=b.grad))

        a = torch.tensor([1 + 0.5j, -0.75 - 1.2j, complex(-0.5, -0.0)], dtype=dtype,
                         requires_grad=True)
        value = a.log().exp()
        upstream = torch.tensor([0.5 + 0.75j, -2j, 0.25 - 0.25j], dtype=dtype)
        value.backward(upstream)
        store(f"{kind}.analytic", dict(a=a, value=value, upstream=upstream, a_grad=a.grad))

        a.grad = None
        b = torch.tensor([0.5 - 1.5j, 2.25 + 0.5j, 1.0 + 0.25j], dtype=dtype,
                         requires_grad=True)
        value = torch.vdot(a, b)
        upstream = torch.tensor(0.25 - 0.5j, dtype=dtype)
        value.backward(upstream)
        store(f"{kind}.vdot", dict(a=a, b=b, value=value, upstream=upstream,
                                   a_grad=a.grad, b_grad=b.grad))

    real = torch.tensor([[0.5], [-1.5]], dtype=torch.float64, requires_grad=True)
    imag = torch.tensor([[1.0, -0.5, 0.125]], dtype=torch.float64, requires_grad=True)
    factor = torch.tensor([[0.5, -1.25, 0.75]], dtype=torch.float32, requires_grad=True)
    complex_value = torch.complex(real, imag) * factor
    loss = complex_value.abs().sum() + complex_value.imag.sum() * 0.2
    loss.backward()
    store("parts", dict(real=real, imag=imag, factor=factor, value=complex_value, loss=loss,
                        real_grad=real.grad, imag_grad=imag.grad, factor_grad=factor.grad))

    source = torch.arange(12, dtype=torch.float32).reshape(3, 4).requires_grad_()
    imaginary = torch.view_as_complex(source[:, 2:]).conj().imag
    loss = (imaginary * imaginary).sum()
    loss.backward()
    store("reinterpret", dict(source=source, loss=loss, grad=source.grad))

    payload = torch.tensor([[0, -2147483648], [0x7fc0002a, 0x3f800000]], dtype=torch.int32)
    fixtures["cx.checkpoint.c64"] = torch.view_as_complex(payload.view(torch.float32))


def record_meta(fixtures):
    dtypes = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex32, torch.complex64, torch.complex128,
    )

    def meta(*shape, **kwargs):
        return torch.empty(shape, device="meta", **kwargs)

    def record(name, tensor):
        assert tensor.is_meta, name
        fixtures[f"meta.{name}"] = torch.tensor(
            [dtypes.index(tensor.dtype), tensor.is_conj(), tensor.is_contiguous(),
             tensor.requires_grad, tensor.is_leaf, tensor._version, tensor.storage_offset(),
             tensor.ndim, *tensor.shape, *tensor.stride()],
            dtype=torch.int64,
        )

    original = meta(3, 4, requires_grad=True)
    transposed = original.transpose(0, 1)
    dense = meta(4, 3)
    record("transpose", transposed)
    record("transpose_add", transposed + dense)
    record("dense_add", dense + transposed)
    record("render_contiguous", transposed.contiguous())
    record("reshape_copy", transposed.reshape(-1))
    stepped = original.as_strided((3, 2), (4, 2), 1).transpose(0, 1)
    record("strided_storage_offset", stepped)
    record("cast_preserve_order", stepped.to(torch.bfloat16))
    cpu = torch.ones(3, 4)
    record("convert_preserve_order", cpu.as_strided((2, 4), (8, 1)).T.to("meta"))
    with torch.no_grad():
        record("no_grad_view", original.transpose(0, 1))
    record("unbacked_storage", meta(1).as_strided((2, 3), (1, 1), storage_offset=5))
    record("factory_strided", torch.empty_strided((3, 2), (1, 3), device="meta", dtype=torch.int64))

    record("expand_permute", meta(3, 1).expand(2, -1, 4).permute(1, 0, 2))
    record("empty_binary", meta(1, 0, 3).permute(2, 0, 1) + meta(3, 1, 0))
    record("integer_sum", meta(2, 3, dtype=torch.bool).sum())
    record("mixed_scalar", meta(2, 3, dtype=torch.int16) / torch.ones((), dtype=torch.float64))

    matrix = meta(2, 3, 4, requires_grad=True)
    other = meta(1, 4, 5, requires_grad=True)
    product = matrix @ other
    record("batch_product", product)
    product.sum().backward()
    record("matrix_grad", matrix.grad)
    record("matrix_broadcast_grad", other.grad)
    record("folded_matmul_dtype", meta(3) @ meta(2, 4, 3, dtype=torch.float64).transpose(-1, -2))
    record("batched_matmul_dtype", meta(2, 3, 4, dtype=torch.float64) @ meta(2, 4, 5))
    record("matvec_dtype", meta(2, 3, dtype=torch.int16) @ meta(3, dtype=torch.int8))

    complex = meta(3, 2, dtype=torch.complex64, requires_grad=True).transpose(0, 1)
    conjugated = complex.conj()
    record("conj", conjugated)
    record("imag", conjugated.imag)
    record("resolve_conj", conjugated.resolve_conj())
    record("real_pairs", torch.view_as_real(complex))
    record("complex_pairs", torch.view_as_complex(torch.view_as_real(complex)))
    real_operand = meta(1, 3, requires_grad=True)
    combined = torch.complex(real_operand, torch.zeros(()))
    record("complex", combined)
    combined.backward(meta(1, 3, dtype=torch.complex64))
    record("complex_grad", real_operand.grad)

    (transposed + dense).sum().backward()
    record("view_grad", original.grad)
    leaf = torch.empty_strided((3, 4), (1, 3), device="meta", requires_grad=True)
    leaf.sum().backward()
    record("strided_leaf_grad", leaf.grad)
    sparse_layout = torch.empty_strided((3, 4), (8, 1), device="meta", requires_grad=True)
    sparse_layout.sum().backward()
    record("non_dense_leaf_grad", sparse_layout.grad)
    with torch.no_grad():
        transposed.zero_()
    record("shared_version", original)


def record_views(fixtures):
    dtypes = (torch.float32, torch.float64, torch.complex64)

    for device in ("cpu", "meta"):
        def data(*shape, tracked=False):
            values = torch.arange(math.prod(shape), dtype=torch.float32, device=device)
            return values.reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            assert tensor.device.type == device, name
            key = f"views.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.storage_offset(),
                 tensor.is_contiguous(), tensor.requires_grad, tensor.is_leaf, tensor.is_conj(),
                 *tensor.shape, *tensor.stride()],
                dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(
                    memory_format=torch.contiguous_format
                )

        def record_many(name, tensors):
            fixtures[f"views.{device}.{name}.count"] = torch.tensor([len(tensors)], dtype=torch.int64)
            for i, tensor in enumerate(tensors):
                record(f"{name}.{i}", tensor)

        original = data(2, 3, 4, 5, tracked=True)
        moved = original.movedim((0, -1), (-2, 0))
        record("movedim", moved)
        view = moved[-4:5:2].narrow(-1, -3, 2).select(1, -1)
        record("slice_narrow_select", view)
        diag = view.diagonal(-1, 0, -1)
        record("diagonal", diag)
        record("empty_diagonal", view.diagonal(sys.maxsize, 0, -1))
        unfolded = view.unfold(0, 2, 1)
        record("unfold", unfolded)
        record("zero_window", view.unfold(1, 0, 1))
        record("flatten", view.flatten(0, -1))
        expanded = diag.unsqueeze(0).unsqueeze(-1).unsqueeze(-2)
        record("squeeze_dims", expanded.squeeze((0, -1)))
        record("squeeze_all", expanded.squeeze())
        record("squeeze_nonunit", expanded.squeeze(1))
        record("alias", torch.ops.aten.alias(diag))
        complex = torch.view_as_complex(data(2, 3, 4, 2, tracked=True))
        record("adjoint", complex.adjoint())
        record("matrix_transpose", complex.mT)
        record("scalar_transpose", data(tracked=True).t())

        source = data(5, 3, tracked=True).t()
        record_many("sections", source.tensor_split(8, -1))
        indices = torch.tensor([-1, 1, 1, 8, -9], dtype=torch.int64)
        record_many("indices", source.tensor_split(indices, -1))
        record_many("scalar_sections", source.tensor_split(torch.tensor(2), -1))
        record_many("chunks", source.chunk(4, -1))
        record_many("split", source.split(2, -1))
        record_many("sizes", source.split((0, 2, 0, 3), -1))
        record_many("unbind", source.unbind(-2))
        record_many("empty_chunks", data(3, 0).chunk(4, -1))
        record_many("hsplit", torch.hsplit(source, 5))
        record_many("vsplit_at", torch.vsplit(source, (2, -2)))
        record_many("dsplit", torch.dsplit(unfolded, 2))

        leaf = data(4, 5, tracked=True)
        plane = leaf.t()
        small = plane.tensor_split([2, 1], -1)
        empty = data(0, tracked=True).to(torch.float64)
        cat = torch.cat((small[0], empty, small[2]), -1)
        record("promoted_cat", cat)
        cat.sum().backward()
        record("join_grad", leaf.grad)
        record("stack", torch.stack((plane, plane), 1))
        one = data(tracked=True)
        two = data(tracked=True).to(torch.float64)
        record("stack_scalars", torch.stack((one, two), -1))
        record("empty_cat", torch.cat((data(0, tracked=True),), 99))
        vectors = (data(3, tracked=True), data(3))
        record("atleast_1d", torch.atleast_1d(data(tracked=True)))
        record("atleast_2d", torch.atleast_2d(vectors[0]))
        record("atleast_3d", torch.atleast_3d(vectors[0]))
        record("hstack", torch.hstack(vectors))
        record("vstack", torch.vstack(vectors))
        record("dstack", torch.dstack(vectors))
        record("column_stack", torch.column_stack(vectors))

        channels = data(2, 4, 5, 3, tracked=True).permute(0, 3, 1, 2)
        mixed = channels.to(torch.float64)
        record("channels_cat", torch.cat((channels, mixed), -1))
        record("channels_stack", torch.stack((channels, channels), 1))
        record("channels_stack_last", torch.stack((channels, channels), -1))
        record("mixed_layout_cat", torch.cat((channels, channels.contiguous()), 0))


def record_reductions(fixtures):
    dtypes = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex32, torch.complex64, torch.complex128,
    )

    for device in ("cpu", "meta"):
        def floats(values, shape, tracked=False):
            return torch.tensor(values, dtype=torch.float32, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            assert tensor.device.type == device, name
            key = f"reduce.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()],
                dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(
                    memory_format=torch.contiguous_format
                )

        f = floats([0, 1, 2, 2, -1, 4, 1, 0, 0, 3, 1, 1], (2, 2, 3), True)
        transposed = f.transpose(0, 2)
        record("sum_axes", transposed.sum((-1, 0), keepdim=True, dtype=torch.float64))
        mean = transposed.mean((2, 0))
        record("mean_axes", mean)
        mean.sum().backward()
        record("mean_input_grad", f.grad)
        f.grad = None
        product = transposed.prod(-1, keepdim=True, dtype=torch.float64)
        record("prod_axis", product)
        product.sum().backward()
        record("prod_input_grad", f.grad)
        zeros = floats([0, 0, float("inf")], (3,), True)
        product = zeros.prod()
        record("product_multiple_zeros", product)
        product.backward()
        record("product_multiple_zeros_grad", zeros.grad)
        zeros.grad = None
        product = zeros.prod(0)
        record("product_axis_multiple_zeros", product)
        product.backward()
        record("product_axis_multiple_zeros_grad", zeros.grad)

        signed = floats([0, -3, 2, -1, 4, 0], (2, 3)).to(torch.int16)
        record("integer_sum", signed.sum())
        record("sum_to_size", signed.sum_to_size(3))
        record("sum_to_same_size", signed.sum_to_size(2, 3))
        record("integer_mean_cast", signed.mean(0, dtype=torch.float64))
        record("integer_prod", signed.prod(0))
        record("boolean_sum", signed.sum(0, dtype=torch.bool))
        record("boolean_prod", signed.prod(dtype=torch.bool))
        record("integer_lse", signed.logsumexp(1))
        record("any", signed.any())
        record("all_axis", signed.all(0, keepdim=True))
        record("count", signed.count_nonzero((1, 0)))
        byte_values = floats([2, 0, 6, 1, 0, 3], (2, 3)).to(torch.uint8).t()
        record("byte_all_none", byte_values.all([]))
        record("byte_any_axis", byte_values.any(-1, keepdim=True))

        empty = torch.empty((2, 0, 3), device=device, requires_grad=True)
        record("empty_sum", empty.sum(1))
        record("empty_mean", empty.mean(1))
        record("empty_prod", empty.prod(1, keepdim=True))
        record("empty_all", empty.all(1))
        record("empty_any", empty.any(1))
        record("empty_lse", empty.logsumexp(1))
        record("empty_argmax_nonempty_axis", empty.argmax(0))
        record("scalar_mean", floats([12], (), True).mean(-1, keepdim=True))

        nan = float("nan")
        x = floats([1, nan, 1, 3, nan, nan, nan, nan, 2, -1, 2, 2], (3, 4), True)
        n = x.nanmean(1, keepdim=True)
        record("nanmean", n)
        record("nansum", x.nansum(1, dtype=torch.float64))
        n.sum().backward()
        record("nanmean_grad", x.grad)
        x.grad = None
        a = x.amax(-1)
        record("amax", a)
        a.sum().backward()
        record("amax_grad", x.grad)
        x.grad = None
        maximum = x.max()
        maximum.backward()
        record("max", maximum)
        record("max_grad", x.grad)
        x.grad = None
        values, indices = x.max(1, keepdim=True)
        record("max_dim_values", values)
        record("max_dim_indices", indices)
        values.sum().backward()
        record("max_dim_grad", x.grad)
        values, indices = x.min(-1)
        record("min_dim_values", values)
        record("min_dim_indices", indices)
        record("argmin", x.argmin(keepdim=True))
        record("argmax", x.argmax(-1))
        record("amin", x.amin((0, 1), keepdim=True))
        min_value, max_value = x.aminmax(dim=1, keepdim=True)
        record("aminmax_min", min_value)
        record("aminmax_max", max_value)


        x = floats([1000, 1001, 1002, -1000, -1002, -1003], (2, 3), True)
        lse = x.logsumexp(-1)
        record("real_lse", lse)
        lse.sum().backward()
        record("real_lse_grad", x.grad)
        half = floats([512, 0.5, -512, 1, 0.25, 0.25], (2, 3)).to(torch.float16)
        record("half_sum", half.sum(1))
        record("half_mean", half.mean(1))
        record("half_nanmean", half.nanmean())
        record("half_var", half.var(-1, correction=1))

        x = floats([3, 0, 15, 4, 4, 4, 2, 4, 6, 8, -1, 3], (2, 2, 3), True)
        variance, mean = torch.var_mean(x, dim=(-1, 0), correction=0.5, keepdim=True)
        record("var_mean_var", variance)
        record("var_mean_mean", mean)
        (variance + mean).sum().backward()
        record("var_mean_grad", x.grad)
        x.grad = None
        std, mean = torch.std_mean(x, dim=-1, correction=1)
        record("std_mean_std", std)
        record("std_mean_mean", mean)
        std.sum().backward()
        record("std_mean_grad", x.grad)
        record("std_all", x.std(correction=0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            record("var_degenerate", x.var(1, correction=3, keepdim=True))

        z = torch.tensor([[1 + 2j, -2 + 1j], [3 - 1j, 0.5 + 0.5j]],
                         dtype=torch.complex64, device=device, requires_grad=True)
        record("complex_mean", z.mean(1, keepdim=True))
        prod = z.prod(-1)
        record("complex_prod", prod)
        prod.real.sum().backward()
        record("complex_prod_grad", z.grad)
        z.grad = None
        lse = z.logsumexp(-1)
        record("complex_lse", lse)
        lse.real.sum().backward()
        record("complex_lse_grad", z.grad)
        z.grad = None
        var = z.var(correction=1)
        record("complex_var", var)
        var.backward()
        record("complex_var_grad", z.grad)


def record_ordering(fixtures):
    dtypes = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex32, torch.complex64, torch.complex128,
    )

    for device in ("cpu", "meta"):
        def data(values, shape, tracked=False):
            return torch.tensor(values, dtype=torch.float32, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            assert tensor.device.type == device, name
            key = f"order.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(
                    memory_format=torch.contiguous_format
                )

        def pair(name, result):
            values, indices = result
            record(f"{name}.values", values)
            record(f"{name}.indices", indices)

        nan = float("nan")
        source = data([3, -1, 2, 7, 2, 2, 3, -2, nan, 0, 1, 4], (6, 2), True)
        tensor = source.t()
        sort = tensor.sort(dim=-1, stable=True)
        pair("stable_sort", sort)
        pair("descending_sort", tensor.sort(dim=1, descending=True, stable=True))
        record("argsort", tensor.argsort(dim=-1, stable=True))
        record("msort", tensor.msort())
        weights = data(list(range(1, 13)), (2, 6))
        sort.values.backward(weights)
        record("sort_grad", source.grad)
        pair("strided_sort", tensor[:, ::2].sort(dim=1, stable=True))

        pair("kth", tensor.kthvalue(3, dim=1, keepdim=True))
        pair("median_dim", tensor.median(dim=-1, keepdim=True))
        pair("nanmedian_dim", tensor.nanmedian(dim=-1))
        median = tensor.median()
        record("median", median)
        source.grad = None
        median.backward()
        record("median_grad", source.grad)
        record("nanmedian", tensor.nanmedian())

        top = data([9, nan, 5, 4, -5, 0, -2, 6], (2, 4), True)
        topk = top.topk(2, 1, largest=True, sorted=True)
        pair("topk_largest", topk)
        topk.values.sum().backward()
        record("topk_grad", top.grad)
        pair("topk_smallest", top.topk(3, -1, largest=False, sorted=True))
        empty = data([], (2, 0), True)
        pair("topk_empty", empty.topk(0, 1, sorted=False))
        record("median_empty", empty.median())
        scalar = data([7], (), True)
        pair("topk_scalar", scalar.topk(0, -1))

        cum = data([2, 2, 1, 3, 3, nan, 1, nan], (1, 8), True).t().detach().requires_grad_(True)
        maximum = cum.cummax(0)
        pair("cummax", maximum)
        pair("cummin", cum.cummin(-2))
        maximum.values.sum().backward()
        record("cummax_grad", cum.grad)

        summable = data([1.0e8, 1, -1.0e8, 3, 0, 2], (2, 3), True)
        record("cumsum", summable.cumsum(-1))
        record("cumsum_cast", summable.t().cumsum(0, dtype=torch.float64))
        summable.cumsum(1).backward(data([1, 2, 3, 4, 5, 6], (2, 3)))
        record("cumsum_grad", summable.grad)
        wide = data([1, 2, 3], (3,)).to(torch.float64).requires_grad_(True)
        narrow = wide.cumsum(0, dtype=torch.float16)
        record("narrow_cumsum", narrow)
        narrow.backward(data([4096, 0.125, 0.125], (3,)).to(torch.float16))
        record("narrow_cumsum_grad", wide.grad)
        integer = data([3, -4, 2, 0], (4,)).to(torch.int16)
        record("integer_cumsum", integer.cumsum(0))
        record("integer_cumprod", integer.cumprod(-1))

        product = data([2, 0, -3, 0, 1, 2, -2, 3], (2, 4), True)
        result = product.t().cumprod(0)
        record("cumprod", result)
        result.sum().backward()
        record("cumprod_grad", product.grad)
        no_zeros = data([2, 1, -3, 2], (2, 2), True)
        result = no_zeros.cumprod(1, dtype=torch.float64)
        record("cumprod_cast", result)
        result.sum().backward()
        record("cumprod_cast_grad", no_zeros.grad)

        log = data([-1000, -999, 990, 1000, 999, -999.5], (2, 3), True)
        result = log.logcumsumexp(-1)
        record("logcumsumexp", result)
        result.backward(data([-3, 2, 1, 0, -1, 0.5], (2, 3)))
        record("logcumsumexp_grad", log.grad)
        infinity = data([-float("inf"), -float("inf"), 0, float("inf"), float("inf"), nan], (2, 3))
        record("nonfinite_logcumsumexp", infinity.logcumsumexp(1))
        half = data([512, 0.5, -512, 1, 0.25, 0.25], (2, 3)).to(torch.float16)
        record("half_logcumsumexp", half.logcumsumexp(1))
        record("half_cumprod", half.cumprod(-1))

        z = torch.tensor([[1 + 2j, 0j], [3 - 1j, 0.5 + 0.5j]], dtype=torch.complex64,
                         device=device, requires_grad=True)
        product = z.cumprod(1)
        record("complex_cumprod", product)
        product.real.sum().backward()
        record("complex_cumprod_grad", z.grad)
        z.grad = None
        lse = z.logcumsumexp(1)
        record("complex_logcumsumexp", lse)
        lse.real.sum().backward()
        record("complex_logcumsumexp_grad", z.grad)
        mixed = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex64,
                             device=device, requires_grad=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            product = mixed.cumprod(0, dtype=torch.float64)
        record("complex_real_cumprod", product)
        product.sum().backward()
        record("complex_real_cumprod_grad", mixed.grad)


def record_selection(fixtures):
    dtypes = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex32, torch.complex64, torch.complex128,
    )

    for device in ("cpu", "meta"):
        def data(values, shape, tracked=False):
            return torch.tensor(values, dtype=torch.float32, device=device).reshape(shape).detach().requires_grad_(tracked)

        def ix(values, shape, dtype):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape)

        def record(name, tensor):
            assert tensor.device.type == device, name
            key = f"select.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(
                    memory_format=torch.contiguous_format
                )

        x = data(list(range(24)), (2, 3, 4), True)
        view = x.transpose(0, -1)
        idx = ix([1, 2, 0, 2, 0, 1, 0, 1], (2, 2, 2), torch.int32)
        gather = view.gather(1, idx)
        record("gather", gather)
        gather.sum().backward()
        record("gather_grad", x.grad)
        x.grad = None
        idx = torch.tensor([[0, -1], [-1, 4], [-24, 11]], dtype=torch.long)
        take = view.take(idx)
        record("take", take)
        take.sum().backward()
        record("take_grad", x.grad)
        x.grad = None
        idx = ix([2, 0, 2], (3,), torch.int32)
        selected = view.index_select(-2, idx)
        record("index_select", selected)
        selected.sum().backward()
        record("index_select_grad", x.grad)
        empty = torch.empty((2, 0, 3, 4), dtype=torch.float32, device=device)
        record("empty_gather", view.gather(-1, empty))
        record("scalar_index_select", data([5], (), True).index_select(0, ix([0], (), torch.int64)))

        x = data([1, 3, 5, 2, 4, 6], (2, 1, 3), True)
        idx = ix([2, 1, 0, 2], (1, 2, 2), torch.int64)
        along = x.take_along_dim(idx, dim=-1)
        record("take_along", along)
        along.sum().backward()
        record("take_along_grad", x.grad)
        record("take_along_flat", x.take_along_dim(idx))

        target = data([3, 4, 5, 6, 7, 8], (3, 2), True)
        target_view = target.t()
        source = data([0, 7, -2, 1, 3, 4], (2, 3), True)
        idx = ix([0, 0, 1, 1, 1, 2], (2, 3), torch.int32)
        added = target_view.scatter_add(1, idx, source)
        record("scatter_add", added)
        added.sum().backward()
        record("scatter_add_target_grad", target.grad)
        record("scatter_add_source_grad", source.grad)
        target.grad = source.grad = None
        replaced = target_view.scatter(1, idx, source)
        record("scatter", replaced)
        replaced.sum().backward()
        record("scatter_target_grad", target.grad)
        record("scatter_source_grad", source.grad)
        empty = torch.empty(0, dtype=torch.float64, device=device)
        record("empty_scatter", target_view.scatter_add(1, empty, source.detach()))

        source = data([1, 4, 2, 5], (2, 2), True)
        idx = ix([1, 1], (2,), torch.int32)
        added = target_view.index_add(-1, idx, source, alpha=-0.5)
        record("index_add", added)
        added.sum().backward()
        record("index_add_source_grad", source.grad)
        target.grad = source.grad = None
        copied = target_view.index_copy(1, idx.long(), source)
        record("index_copy", copied)
        copied.sum().backward()
        record("index_copy_target_grad", target.grad)
        record("index_copy_source_grad", source.grad)

        target.grad = None
        idx = ix([-1, 0, -1], (3,), torch.int64)
        filled = target_view.index_fill(-1, idx, 5.)
        record("index_fill", filled)
        filled.sum().backward()
        record("index_fill_grad", target.grad)
        target.grad = None
        idx = ix([0, 2, 2, 1], (2, 2), torch.int32)
        filled = target_view.scatter(-1, idx, -3.)
        record("scatter_value", filled)
        filled.sum().backward()
        record("scatter_value_grad", target.grad)

        values = [1, 7, 2, 8, 3, 9, 4, 0, 5, 12, 6, -3]
        x = data(values, (3, 4), True)
        view = x.t()
        q = data([0, 0.25, 0.5, 0.9, 1], (5,), True)
        for mode in ("linear", "lower", "higher", "nearest", "midpoint"):
            y = view.quantile(q, dim=-1, keepdim=True, interpolation=mode)
            record(mode, y)
            if mode == "linear":
                y.sum().backward()
                record("quantile_grad", x.grad)
                record("probability_grad", q.grad)
        record("quantile_all", view.quantile(0.25, keepdim=True))
        record("quantile_empty_q", view.quantile(data([], (0,), True), dim=1))
        record("quantile_scalar_input", data([5], (), True).quantile(q, dim=-1, keepdim=True))
        nan = float("nan")
        x = data([1, nan, 4, 3, nan, nan, nan, nan], (2, 4), True)
        q = data([0, 0.4, 1], (3,), True)
        record("quantile_with_nan", x.quantile(q, dim=1))
        y = x.nanquantile(q, dim=1)
        record("nanquantile", y)
        y.sum().backward()
        record("nanquantile_grad", x.grad)
        record("nan_prob_grad", q.grad)
        double = data(values, (3, 4)).double()
        record("double_quantile", double.quantile(0.31, dim=0, interpolation="midpoint"))


def record_masks(fixtures):
    dtypes = (
        torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex32, torch.complex64, torch.complex128,
    )
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            assert tensor.device.type == device, name
            key = f"mask.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().clone(memory_format=torch.contiguous_format)

        mask = data([True, False, False, True, True, False], (3, 2), torch.bool).T
        lhs = data([4, 8], (2, 1), torch.float32, True)
        rhs = data([1, 2, 3], (1, 3), torch.float64, True)
        result = torch.where(mask, lhs, rhs)
        record("where", result)
        result.backward(data([1, 2, 3, 4, 5, 6], (2, 3), torch.float64))
        record("where_lhs_grad", lhs.grad)
        record("where_rhs_grad", rhs.grad)
        scalar = data([7], (), torch.int8)
        record("scalar_self", torch.where(mask, 3, scalar))
        record("scalar_other", torch.where(mask, rhs, -2.5))
        record("scalar_both", torch.where(mask, True, 3.5))
        record("empty_where", torch.where(
            data([], (0, 3), torch.bool), lhs[:1], rhs,
        ))

        mask = data([True, False, True], (1, 3), torch.bool)
        value = data([2.5], (), torch.float64, True)
        lhs.grad = None
        result = lhs.masked_fill(mask, value)
        record("fill_tensor", result)
        result.sum().backward()
        record("fill_lhs_grad", lhs.grad)
        record("fill_value_grad", value.grad)
        record("fill_scalar", lhs.masked_fill(mask, -3.5))

        lhs.grad = None
        source = data([2, 6, 3, 7, 5, 9], (3, 2), torch.float32, True)
        result = lhs.masked_scatter(mask, source.T)
        record("scatter", result)
        result.sum().backward()
        record("scatter_lhs_grad", lhs.grad)
        record("scatter_source_grad", source.grad)
        inplace = data([1, 2, 3, 4, 5, 6], (3, 2)).T
        record("fill_inplace", inplace.masked_fill_(mask, -8))
        record("fill_tensor_inplace", inplace.masked_fill_(mask, value.detach()))
        record("scatter_inplace", inplace.masked_scatter_(mask, source.detach().T))

        grad = data([1, 2, 3, 4, 5, 6], (2, 3), tracked=True)
        padded = torch.ops.aten.masked_scatter_backward(grad, mask, (3, 2))
        record("scatter_backward", padded)
        padded.sum().backward()
        record("scatter_backward_grad", grad.grad)
        grad = data([1, 2, 3, 4, 5], (5,), tracked=True)
        selected_grad = torch.ops.aten.masked_select_backward(grad, inplace, mask)
        record("select_backward", selected_grad)
        selected_grad.sum().backward()
        record("select_backward_grad", grad.grad)

        nonzero = data([0, 4, float("nan"), -0.0, -2, 0], (3, 2), torch.float64).T
        record("nonzero_pad", torch.nonzero_static(nonzero, size=5, fill_value=-7))
        record("nonzero_truncate", torch.nonzero_static(nonzero, size=2))
        record("nonzero_zero_size", torch.nonzero_static(nonzero, size=0))
        record("nonzero_scalar_static", torch.nonzero_static(value, size=2))
        if device == "cpu":
            lhs.grad = None
            result = lhs.masked_select(mask)
            record("select", result)
            result.backward(data([1, 2, 4, 8], (4,)))
            record("select_grad", lhs.grad)
            record("nonzero", nonzero.nonzero())
            record("argwhere", torch.argwhere(nonzero))
            record("nonzero_empty", data([], (0, 2, 3)).nonzero())
            record("nonzero_scalar_true", value.nonzero())
            record("nonzero_scalar_false", data([False], (), torch.bool).nonzero())
            record("nonzero_complex", data([0j, 2j, 3+0j], (1, 3), torch.complex64).nonzero())
            for axis, coordinates in enumerate(torch.where(mask)):
                record(f"coordinates_{axis}", coordinates)
            record("coordinates_scalar", torch.where(value)[0])


def record_advanced_index(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
              torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            key = f"advanced.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(memory_format=torch.contiguous_format)

        x = data(list(range(24)), (2, 3, 4), tracked=True)
        view = x.permute(2, 0, 1)
        a = data([1, 0], (2,), torch.int32)
        b = data([2, -1, 1, 2], (2, 2), torch.int64).T
        scalar = data([1], (), torch.int64)
        index = torch.ops.aten.index.Tensor
        record("leading", index(view, [a, None]))
        record("middle", index(view, [None, a]))
        record("adjacent", index(view, [None, a, b]))
        record("scalar_first", index(view, [scalar, None]))
        record("scalar_middle", index(view, [None, scalar]))
        small = data([0, -1, 1, 0], (2, 2), torch.int64).T
        record("scalar_and_tensor", index(view, [scalar, small]))
        record("empty", index(view, [None, data([], (0,), torch.int64)]))
        result = index(view, [a, None, b])
        record("separated", result)
        result.backward(data(list(range(1, 9)), (2, 2, 2)))
        record("index_grad", x.grad)
        record("unsafe", torch.ops.aten._unsafe_index.Tensor(view, [a, None, b]))

        cpu_mask = torch.tensor([[True, False, True], [False, True, False]])
        tail = data([1, 3, -1], (3,), torch.int64)
        record("mask_and_tensor", index(x, [cpu_mask, tail]))
        record("mask_only", index(x, [cpu_mask]))
        record("byte_mask", index(x, [cpu_mask.to(torch.uint8 if device == "cpu" else torch.int8)]))

        source = data([5, 7], (1, 2, 1), tracked=True)
        for accumulate in (False, True):
            x.grad = source.grad = None
            result = torch.ops.aten.index_put(view, (a, None, b), source, accumulate)
            name = "add" if accumulate else "copy"
            record(name, result)
            result.sum().backward()
            record(f"{name}_input_grad", x.grad)
            record(f"{name}_source_grad", source.grad)
            record(f"{name}_unsafe", torch.ops.aten._unsafe_index_put(view, (a, None, b), source, accumulate))

        fresh = data(list(range(24)), (2, 3, 4)).permute(2, 0, 1)
        torch.ops.aten.index_put_(fresh, (a, None, b), source.detach(), True)
        record("index_put_inplace", fresh)
        if device == "cpu":
            ints = data([1, 2, 3, 4], (2, 2), torch.int64)
            record("scalar_mask_fill", ints.index_put(
                (torch.tensor([True, False]),), torch.tensor(3.75)
            ))
            duplicate = data([1, 1, 1], (3,), torch.int64)
            reduced = data([1024, 1024], (2,), torch.float16)
            steps = data([0.5, 0.5, 0.5], (3,), torch.float16)
            record("half_accumulate", reduced.index_put((duplicate,), steps, True))
            half = data([1, 2], (2,), torch.float16, tracked=True)
            picked = index(half, [duplicate])
            picked.backward(data([1024, 0.5, 0.5], (3,), torch.float16))
            record("half_index_grad", half.grad)

        flat = data([0, -1, 6, 0], (4,), torch.int64)
        source = data([10, 20, 30, 40], (2, 2), tracked=True)
        for accumulate in (False, True):
            x.grad = source.grad = None
            result = view.put(flat, source, accumulate)
            name = "put_add" if accumulate else "put_copy"
            record(name, result)
            result.sum().backward()
            record(f"{name}_input_grad", x.grad)
            record(f"{name}_source_grad", source.grad)
        fresh.put_(flat, source.detach(), accumulate=True)
        record("put_inplace", fresh)


def record_indexed_reductions(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
              torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            key = f"indexed_reduce.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(memory_format=torch.contiguous_format)

        for name in ("scatter_reduce", "index_reduce"):
            a = data([3, 0, 1, 7], (4,), tracked=True)
            b = data([3, 0, 2, 1, 2, 0], (6,), tracked=True)
            i = data([0, 1, 1, 2, 2, 2], (6,), torch.int32)
            modes = ("prod", "mean", "amin", "amax")
            if name == "scatter_reduce":
                modes = ("sum", *modes)
            for mode in modes:
                for include in (True, False):
                    a.grad = b.grad = None
                    key = f"{name}_{mode}_{include}"
                    index = i.long() if name == "index_reduce" and not include else i
                    result = getattr(a, name)(0, index, b, mode, include_self=include)
                    record(key, result)
                    result.backward(data([3, 4, -2, 5], (4,)))
                    record(f"{key}_input", a.grad)
                    record(f"{key}_source", b.grad)

        a = data([0, 2, -3, 4, 5, 0], (3, 2), tracked=True)
        b = data([3, 5, 1, 2, 7, 3, 7, 9], (4, 2), tracked=True)
        i = data([0, 1, 1, 0, 1, 2, 0, 1], (4, 2), torch.int64)
        result = a.T.scatter_reduce(-1, i.T, b.T, "mean", include_self=False)
        record("scatter_strided", result)
        result.sum().backward()
        record("scatter_strided_input", a.grad)
        record("scatter_strided_source", b.grad)
        a.grad = b.grad = None
        j = data([1, 2, 0, 1], (4,), torch.int32)
        result = a.T.index_reduce(-1, j, b.T, "prod")
        record("slice_strided", result)
        result.sum().backward()
        record("slice_strided_input", a.grad)
        record("slice_strided_source", b.grad)

        a = a.detach().T
        record("scatter_inplace", a.scatter_reduce_(-1, i.T, b.detach().T, "amax"))
        record("slice_inplace", a.index_reduce_(-1, j, b.detach().T, "amin", include_self=False))

        a = data([6, 4], (2,), tracked=True)
        b = data([2, 3, 6], (3,), tracked=True)
        i = data([0], (1,), torch.int64)
        for op in ("prod", "amin"):
            a.grad = b.grad = None
            result = a.scatter_reduce(0, i, b, op, include_self=False)
            result.sum().backward()
            record(f"broadcast_{op}", result)
            record(f"broadcast_{op}_source", b.grad)
        for name in ("scatter_reduce", "index_reduce"):
            for mode in ("prod", "mean", "amin"):
                a = data([-3, 5, 7], (3,), torch.int32)
                b = data([-2, -5, 1], (3,), torch.int32)
                i = data([0, 0, 2], (3,), torch.int64)
                record(f"integer_{name}_{mode}", getattr(a, name)(0, i, b, mode))
            a = data([2048, 2], (2,), torch.float16)
            b = data([1, 1, 1], (3,), torch.float16)
            i = data([0, 0, 0], (3,), torch.int64)
            record(f"half_{name}_mean", getattr(a, name)(0, i, b, "mean"))

        a = data([5, 9], (2,), tracked=True)
        b = data([2], (1,), tracked=True)
        i = data([], (0,), torch.int64)
        result = a.scatter_reduce(0, i, b, "mean", include_self=False)
        result.sum().backward()
        record("empty", result)
        record("empty_input", a.grad)
        record("empty_source", b.grad)
        a = data([2, 3], (2,), tracked=True)
        b = data([3, 5, 7], (3,), tracked=True)
        i = data([0, 1, 1], (3,), torch.int64)
        record("legacy_tensor", torch.ops.aten.scatter.reduce(a, 0, i, b, reduce="multiply"))
        record("legacy_scalar", torch.ops.aten.scatter.value_reduce(a, 0, i, 2.5, reduce="add"))
        a = a.detach()
        record("legacy_tensor_inplace", torch.ops.aten.scatter_.reduce(a, 0, i, b.detach(), reduce="add"))
        record("legacy_scalar_inplace", torch.ops.aten.scatter_.value_reduce(a, 0, i, 2, reduce="multiply"))
        if device == "cpu":
            a = data([float("inf"), 2, 4], (3,), tracked=True)
            b = data([float("nan"), 0, 5], (3,), tracked=True)
            i = data([1, 0, 1], (3,), torch.int64)
            for op in ("prod", "amax"):
                a.grad = b.grad = None
                result = a.scatter_reduce(0, i, b, op)
                result.sum().backward()
                record(f"nonfinite_{op}", result)
                record(f"nonfinite_{op}_input", a.grad)
                record(f"nonfinite_{op}_source", b.grad)
            a = data([True, False], (2,), torch.bool)
            b = data([False, True, False], (3,), torch.bool)
            record("boolean_product", a.scatter_reduce(0, i, b, "prod", include_self=False))
            a = data([1+2j, 3+4j], (2,), torch.complex64)
            b = data([3-4j, 1j, 2+3j], (3,), torch.complex64)
            record("complex_mean", a.scatter_reduce(0, i, b, "mean"))


def record_comparisons(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
              torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            key = f"compare.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(memory_format=torch.contiguous_format)

        raw = [-0., 1., float("nan"), -float("inf"), float("inf"), -2.]
        a = data(raw, (3, 2), tracked=True).T
        b = data([0., 1., float("inf")], (1, 3), torch.float64)
        for name in ("eq", "ne", "lt", "le", "gt", "ge"):
            fn = getattr(torch, name)
            record(name, fn(a, b))
            record(f"{name}_scalar", fn(a, 1.))
            target = data(raw, (3, 2)).T
            record(f"{name}_inplace", getattr(target, name + "_")(b))
            target = data(raw, (3, 2)).T
            record(f"{name}_scalar_inplace", getattr(target, name + "_")(1.))
        for name in ("logical_and", "logical_or", "logical_xor"):
            record(name, getattr(torch, name)(a, b))
            target = data(raw, (3, 2)).T
            record(f"{name}_inplace", getattr(target, name + "_")(b))
        for name in ("isnan", "isinf", "isfinite", "isposinf", "isneginf", "signbit", "isreal", "logical_not"):
            record(name, getattr(torch, name)(a))
        target = data(raw, (3, 2)).T
        record("logical_not_inplace", target.logical_not_())
        scalar = torch.tensor(0., dtype=torch.float32)
        record("cpu_scalar", torch.lt(a, scalar))
        empty = data([], (2, 0, 3)).permute(2, 1, 0)
        record("empty_broadcast", empty.eq(data([1, 2], (1, 1, 2))))
        for slot, strides in enumerate(((1, 99, 3), (2, 99, 1))):
            a = data(raw, (6,)).as_strided((3, 1, 2), strides)
            record(f"singleton_eq_{slot}", a.eq(a))
            record(f"singleton_scalar_{slot}", a.eq(0))
            for predicate in ("isreal", "isfinite", "isinf", "isnan", "signbit"):
                record(f"singleton_{predicate}_{slot}", getattr(a, predicate)())
            a = a.to(torch.complex64).as_strided((3, 1, 2), strides)
            for predicate in ("isreal", "isfinite", "isinf"):
                record(f"singleton_complex_{predicate}_{slot}", getattr(a, predicate)())
        channels_last = data(list(range(12)), (12,), torch.int32).as_strided((1, 3, 2, 2), (99, 1, 6, 3))
        record("channels_last", channels_last.bitwise_not())

        a = data([0, 1, -2, 4, -8, 15], (3, 2), torch.int16).T
        b = data([1, 7, -1], (1, 3), torch.int32)
        for name in ("bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift"):
            fn = getattr(torch, name)
            record(name, fn(a, b))
            record(f"{name}_scalar", fn(a, 2))
            record(f"{name}_from", fn(127, a))
            target = a.clone(memory_format=torch.preserve_format)
            record(f"{name}_inplace", getattr(target, name + "_")(b))
            target = a.clone(memory_format=torch.preserve_format)
            record(f"{name}_scalar_inplace", getattr(target, name + "_")(2))
        record("bitwise_not", a.bitwise_not())
        record("bitwise_not_inplace", a.clone(memory_format=torch.preserve_format).bitwise_not_())
        signed = data([-9, -9, -9, 9, 9, 9], (6,), torch.int8)
        shifts = data([-1, 7, 8, -1, 7, 8], (6,), torch.int8)
        record("signed_shift", torch.bitwise_right_shift(signed, shifts))
        unsigned = data([255, 32, 64, 2], (4,), torch.uint8)
        shifts = data([8, 255, 3, 1], (4,), torch.uint8)
        record("unsigned_shift", torch.bitwise_right_shift(unsigned, shifts))
        record("narrow_scalar", torch.lt(signed, 128))
        record("narrow_scalar_comparison", torch.eq(signed, 247))
        record("negative_unsigned", torch.lt(unsigned, -1))
        record("logical_wrapped_rank0", torch.logical_and(unsigned, data([256], (), torch.int64)))

        a = data([True, False, True, False], (2, 2), torch.bool).T
        b = data([False, True], (2, 1), torch.bool)
        record("boolean_and", a.bitwise_and(b))
        record("boolean_not", a.bitwise_not())
        record("boolean_scalar_promote", a.bitwise_or(2))

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64):
            raw = [1., 2.002, 3.01, -4., -6., 12.]
            a = data(raw, (3, 2), dtype).T
            b = data([1., 3., -6.], (1, 3), dtype)
            record(f"close_real_{dtypes.index(dtype)}", torch.isclose(a, b, rtol=0.01, atol=0.005))
        complex_values = [complex(1, 2), complex(float("nan"), 1), complex(1, float("nan")),
                          complex(float("inf"), 1), complex(2, 3), complex(4, 0)]
        complex_other = [complex(1.002, 2), complex(5, float("nan")), complex(float("nan"), 3),
                         complex(float("inf"), 2), complex(2, 3), complex(5, 0)]
        for dtype in (torch.complex64, torch.complex128):
            a = data(complex_values, (3, 2), dtype).T
            b = data(complex_other, (3, 2), dtype).T
            record(f"close_complex_{dtypes.index(dtype)}", torch.isclose(a, b, rtol=0.005, atol=0.001, equal_nan=True))
            record(f"close_exact_{dtypes.index(dtype)}", torch.isclose(a, b, rtol=0., atol=0.))
            record(f"complex_eq_{dtypes.index(dtype)}", a.eq(b))
            record(f"complex_real_{dtypes.index(dtype)}", a.isreal())
            record(f"complex_nan_{dtypes.index(dtype)}", a.isnan())
            record(f"complex_inf_{dtypes.index(dtype)}", a.isinf())
            record(f"complex_finite_{dtypes.index(dtype)}", a.isfinite())
            record(f"complex_logic_{dtypes.index(dtype)}", a.logical_and(b))
        if device == "meta":
            a = data(raw, (3, 2)).T
            record("meta_float_bits", a.bitwise_not())
            z = data(complex_values, (3, 2), torch.complex64).T
            record("meta_complex_order", z.lt(z))
            record("meta_complex_sign", z.signbit())
        else:
            a = data([2**63 - 1, 2**63 - 2, 2**53], (3,), torch.int64)
            b = data([2**63 - 2, 2**63 - 1, 2**53 + 1], (3,), torch.int64)
            record("exact_int64", a.lt(b))
            logical_values = [
                torch.equal(data([1, 2], (2,), torch.int64), data([1, 2], (2,))),
                torch.equal(a, b),
                torch.allclose(data([1.001], (1,)), data([1., 1.], (2,)), atol=0.01),
                torch.is_nonzero(data([-0.], (1, 1))),
                torch.is_nonzero(data([float("nan")], ())),
            ]
            record("scalar_predicates", torch.tensor(logical_values))


def record_arithmetic(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
              torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            key = f"arithmetic.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.ndim, tensor.requires_grad,
                 tensor.is_leaf, *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                fixtures[f"{key}.values"] = tensor.detach().resolve_conj().clone(memory_format=torch.contiguous_format)

        lhs = [-7.5, 9.5, 2.0, -8.25, 3.0, -1.0]
        a = data(lhs, (3, 2), tracked=True)
        b = data([2.5, -2., 3.], (1, 3), torch.float64, True)
        tensor_ops = {
            "div_trunc": lambda a, b: torch.div(a, b, rounding_mode="trunc"),
            "div_floor": lambda a, b: torch.div(a, b, rounding_mode="floor"),
            "div_true": torch.true_divide,
            "rem": torch.remainder,
            "fmod": torch.fmod,
            "minimum": torch.minimum,
            "maximum": torch.maximum,
            "fmin": torch.fmin,
            "fmax": torch.fmax,
            "copysign": torch.copysign,
        }
        for key, fn in tensor_ops.items():
            a.grad = b.grad = None
            result = fn(a.T, b)
            record(key, result)
            result.backward(data([2, 3, -1, 5, 7, 11], (2, 3), torch.float64))
            record(f"{key}_lhs_grad", a.grad)
            record(f"{key}_rhs_grad", b.grad)
        record("floor_divide", torch.floor_divide(a.T, b))

        scalar_ops = {
            "div_scalar": lambda a: torch.div(a, 1.25),
            "trunc_scalar": lambda a: torch.div(a, -1.75, rounding_mode="trunc"),
            "floor_scalar": lambda a: torch.floor_divide(a, -1.75),
            "rem_scalar": lambda a: torch.remainder(a, -1.75),
            "fmod_scalar": lambda a: torch.fmod(a, -1.75),
            "rem_from": lambda a: torch.remainder(-1.75, a),
            "neg": torch.neg,
            "copysign_scalar": lambda a: torch.copysign(a, -0.),
            "positive": torch.positive,
        }
        for name, fn in scalar_ops.items():
            a.grad = None
            result = fn(a.T)
            record(name, result)
            if name not in ("floor_scalar", "rem_from"):
                result.sum().backward()
                record(f"{name}_grad", a.grad)

        updates = {
            "div_inplace": lambda a, b: a.div_(b),
            "div_scalar_inplace": lambda a, b: a.div_(2.),
            "trunc_inplace": lambda a, b: a.div_(b, rounding_mode="trunc"),
            "floor_mode_inplace": lambda a, b: a.div_(1.75, rounding_mode="floor"),
            "floor_inplace": lambda a, b: a.floor_divide_(b),
            "floor_scalar_inplace": lambda a, b: a.floor_divide_(-1.75),
            "rem_inplace": lambda a, b: a.remainder_(b),
            "rem_scalar_inplace": lambda a, b: a.remainder_(-1.75),
            "fmod_inplace": lambda a, b: a.fmod_(b),
            "fmod_scalar_inplace": lambda a, b: a.fmod_(-1.75),
            "neg_inplace": lambda a, b: a.neg_(),
            "copysign_inplace": lambda a, b: a.copysign_(b),
            "copysign_scalar_inplace": lambda a, b: a.copysign_(-0.),
        }
        for key, fn in updates.items():
            record(key, fn(data(lhs, (3, 2)).T, b.detach()))

        for dtype in (torch.int16, torch.int64):
            a = data([-7, 7, -7, 7, 0, 3], (3, 2), dtype).T
            b = data([-3, 3, 3, -3, 9, -4], (3, 2), dtype).T
            for key in ("div_trunc", "div_floor", "rem", "fmod", "minimum", "maximum"):
                record(f"integral_{dtypes.index(dtype)}_{key}", tensor_ops[key](a, b))
            record(f"integral_{dtypes.index(dtype)}_true", a.div(2))
        a = data([0, 1, 127, 255], (4,), torch.uint8)
        record("unsigned_neg", a.neg())
        record("boolean_maximum", torch.maximum(data([True, False], (2,), torch.bool), data([False, True], (2,), torch.bool)))
        for dtype in (torch.float16, torch.bfloat16):
            a = data([1., 2., -1., -2.], (4,), dtype)
            b = data([1.0001], (), torch.float32)
            record(f"reduced_{dtypes.index(dtype)}_trunc", torch.div(a, b, rounding_mode="trunc"))
            record(f"reduced_{dtypes.index(dtype)}_floor_scalar", torch.div(a, 1.0001, rounding_mode="floor"))
            record(f"reduced_{dtypes.index(dtype)}_floor_fn", torch.floor_divide(a, 1.0001))
            scale = 1.0004 if dtype == torch.float16 else 1.002
            record(f"reduced_{dtypes.index(dtype)}_true_scalar", torch.div(a, scale))
            record(f"reduced_{dtypes.index(dtype)}_true_tensor", torch.div(a, data([scale], (), torch.float32)))
            lhs, rhs = (6416., 93.) if dtype == torch.float16 else (18432., 116.)
            record(f"reduced_{dtypes.index(dtype)}_trunc_single", torch.div(
                data([lhs], (1,), dtype), data([rhs], (1,), dtype), rounding_mode="trunc",
            ))
        a = data([-0., 0., float("nan"), 3., float("nan"), 7.], (6,), tracked=True)
        b = data([0., -0., 8., float("nan"), float("nan"), 7.], (6,), tracked=True)
        for key in ("minimum", "maximum", "fmin", "fmax"):
            a.grad = b.grad = None
            result = tensor_ops[key](a, b)
            record(f"nan_{key}", result)
            record(f"sign_{key}", torch.signbit(result[:2]))
            result.sum().backward()
            record(f"nan_{key}_lhs_grad", a.grad)
            record(f"nan_{key}_rhs_grad", b.grad)
        a.grad = b.grad = None
        result = a.copysign(b)
        record("copysign_zero", result)
        record("copysign_zero_sign", result[:2].signbit())
        result.sum().backward()
        record("copysign_zero_gradient", a.grad)
        record("copysign_sign_operand_gradient", b.grad)
        if device == "cpu":
            a = data([0., -0., 1., -1., float("inf"), -float("inf")], (6,))
            b = data([-3., 3., 0., 0., 3., 3.], (6,))
            for key in ("div_floor", "div_trunc", "rem", "fmod"):
                result = tensor_ops[key](a, b)
                record(f"nonfinite_{key}", result)
                record(f"nonfinite_{key}_sign", result[:2].signbit())


def record_power(fixtures):
    dtypes = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
              torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    for device in ("cpu", "meta"):
        def data(values, shape, dtype=torch.float32, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).detach().requires_grad_(tracked)

        def record(name, tensor):
            key = f"power.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.requires_grad, tensor.is_leaf,
                 *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                values = tensor.detach().resolve_conj().resolve_neg()
                if values.is_complex():
                    values = torch.view_as_real(values)
                fixtures[f"{key}.values"] = values.clone(memory_format=torch.contiguous_format)

        def gradients(name, output, *inputs):
            record(name, output)
            seed = torch.full_like(output, 0.75 + 0.5j if output.is_complex() else -1.25)
            for tensor in inputs:
                tensor.grad = None
            output.backward(seed)
            for i, tensor in enumerate(inputs):
                record(f"{name}_grad{i}", tensor.grad)

        lhs = [0., 0., -3., 0.25, 2., -0.]
        a = data(lhs, (3, 2), tracked=True)
        b = data([0., 3., -1.5], (1, 3), torch.float64, True)
        gradients("tensor", a.T.pow(b), a, b)
        gradients("float_tensor", torch.float_power(a.T, b), a, b)
        for name, exponent in (("zero", 0), ("one", 1), ("two", 2), ("three", 3),
                               ("half", 0.5), ("minus_half", -0.5), ("inverse", -1),
                               ("minus_two", -2), ("fractional", 1.375)):
            gradients(name, a.T.pow(exponent), a)
        for name, base in (("base_zero", 0), ("base_one", 1), ("base_negative", -2),
                           ("base_fractional", 0.75)):
            gradients(name, torch.pow(base, a.T), a)
        gradients("float_scalar", torch.float_power(a.T, -1), a)
        gradients("float_from", torch.float_power(2., a.T), a)

        for name, op in (("sqrt", torch.sqrt), ("rsqrt", torch.rsqrt),
                         ("reciprocal", torch.reciprocal), ("square", torch.square)):
            gradients(name, op(a.T), a)
            record(f"sign_{name}", op(data([0., -0.], (2,))).signbit())
        for dtype in (torch.float16, torch.bfloat16):
            x = data([0.1, 0.37, 0.5127, 1.125, 1.5, 2.7], (3, 2), dtype, True)
            for name, op in (("sqrt", torch.sqrt), ("rsqrt", torch.rsqrt),
                             ("reciprocal", torch.reciprocal), ("square", torch.square),
                             ("pow", lambda x: x.pow(1.03125))):
                gradients(f"reduced{dtypes.index(dtype)}_{name}", op(x.T), x)
        for dtype in (torch.int8, torch.int64):
            x = data([-1, -1, 0, 5, -7, 3], (3, 2), dtype).T
            exponents = data([-3, -2, -5, 0, 5, 41], (3, 2), dtype).T
            record(f"integer{dtypes.index(dtype)}", x.pow(exponents))
            record(f"integer{dtypes.index(dtype)}_square", x.square())
            record(f"integer{dtypes.index(dtype)}_sqrt", x.sqrt())
        flags = data([True, False], (2,), torch.bool)
        record("bool_square", flags.square())
        record("bool_sqrt", flags.sqrt())
        record("empty", a.T[:, :1].pow(data([], (2, 0))))

        z = data([1 + 2j, complex(-4, 0.), complex(-4, -0.), 2 - 3j], (2, 2), torch.complex64, True)
        w = data([0.5 + 0.2j, -1 + 0.1j], (1, 2), torch.complex64, True)
        gradients("complex_tensor", z.T.pow(w), z, w)
        gradients("complex_scalar", z.T.pow(1.5 + 0.2j), z)
        gradients("complex_from", torch.pow(-1.5 + 0.2j, z.T), z)
        gradients("complex_float_power", torch.float_power(z.T, w), z, w)
        for name, op in (("sqrt", torch.sqrt), ("rsqrt", torch.rsqrt),
                         ("reciprocal", torch.reciprocal), ("square", torch.square)):
            gradients(f"complex_{name}", op(z.T), z)
        if device == "cpu":
            z = data([0j, complex(0., -0.), complex(-0., -0.), 1j, complex(float("inf"), 1.)],
                     (5,), torch.complex64)
            for name, op in (("sqrt", torch.sqrt), ("rsqrt", torch.rsqrt),
                             ("reciprocal", torch.reciprocal), ("pow", lambda x: x.pow(2.5))):
                record(f"complex_nonfinite_{name}", op(z))

        for name, op in (
            ("pow", lambda a: a.pow_(b.detach())),
            ("pow_scalar", lambda a: a.pow_(2)),
            ("float_pow", lambda a: a.float_power_(b.detach())),
            ("float_pow_scalar", lambda a: a.float_power_(-1)),
            ("square", torch.Tensor.square_), ("sqrt", torch.Tensor.sqrt_),
            ("rsqrt", torch.Tensor.rsqrt_), ("reciprocal", torch.Tensor.reciprocal_),
        ):
            dtype = torch.float64 if name.startswith("float") else torch.float32
            record(f"inplace_{name}", op(data(lhs, (3, 2), dtype).T))


def record_transcendental(fixtures):
    dtypes = (torch.bool, torch.int8, torch.int64, torch.float16, torch.bfloat16,
              torch.float32, torch.float64, torch.complex32, torch.complex64, torch.complex128)
    names = ("exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos",
             "tan", "sinh", "cosh", "tanh", "sigmoid", "sinc", "deg2rad", "rad2deg")
    real = [0., -0., 0.0003, -0.0003, -1., 1., -2., 2., 0.5, 3., -0.25, 0.8125]
    complex_values = [0j, complex(-0., -0.), 1e-7 - 1e-7j, -1e-7 + 1e-7j,
                      complex(-1, -0.), complex(-2, 0.), 0.5 - 2.125j, -0.25 + 1.375j,
                      5.125 - 2j, -4 + 2j, -14 + 1j, 1e-4 + 9e-5j]
    for device in ("cpu", "meta"):
        def record(name, tensor):
            key = f"transcendental.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.requires_grad, tensor.is_leaf,
                 *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                values = tensor.detach().resolve_conj().resolve_neg()
                if values.is_complex():
                    values = torch.view_as_real(values)
                fixtures[f"{key}.values"] = values.clone(memory_format=torch.contiguous_format)

        for code, dtype in enumerate(dtypes):
            if device == "cpu" and dtype == torch.complex32:
                continue
            values = complex_values if dtype.is_complex else real
            leaf = torch.tensor(values, dtype=dtype, device=device).reshape(3, 4)
            tracked = dtype.is_floating_point or dtype.is_complex
            leaf.requires_grad_(tracked)
            for name in names:
                if name in ("deg2rad", "rad2deg") and dtype.is_complex:
                    continue
                leaf.grad = None
                output = getattr(torch, name)(leaf.T)
                record(f"{code}_{name}", output)
                if tracked:
                    seed = torch.full_like(output, complex(-0.75, 0.625) if dtype.is_complex else -0.75)
                    output.backward(seed)
                    record(f"{code}_{name}_grad", leaf.grad)

                    destination = leaf.detach().clone().T
                    getattr(destination, name + "_")()
                    record(f"{code}_{name}_inplace", destination)

        infinite = float("inf")
        nonfinite = torch.tensor([0., -0., infinite, -infinite, float("nan")], device=device)
        for name in names:
            result = getattr(torch, name)(nonfinite)
            record(f"nonfinite_{name}", result)
            record(f"signed_{name}", result[:2].signbit())

        expanded = torch.ones((3, 1), device=device).expand(3, 4).T
        record("expanded", expanded.log1p())
        record("expanded_angle", expanded.rad2deg())
        record("empty", torch.ones((3, 0), device=device).T.sin())
        if device == "cpu":
            nan = float("nan")
            z = torch.tensor(
                [complex(infinite, 0.), complex(-infinite, 0.), complex(-0., infinite),
                 complex(nan, 0.), complex(infinite, infinite), complex(-infinite, -infinite),
                 complex(1., infinite), complex(infinite, nan), complex(-infinite, nan),
                 complex(0., nan), complex(1., nan), complex(90., 0.), complex(1., 90.)],
                dtype=torch.complex64, device=device,
            )
            for name in names[:-2]:
                record(f"complex_nonfinite_{name}", getattr(torch, name)(z))


def record_matrix_products(fixtures):
    dtypes = (torch.bool, torch.int8, torch.int64, torch.float16, torch.bfloat16,
              torch.float32, torch.float64, torch.complex32, torch.complex64, torch.complex128,
              torch.int32)
    for device in ("cpu", "meta"):
        def record(name, tensor):
            key = f"matrix.{device}.{name}"
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.requires_grad, tensor.is_leaf,
                 *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                values = tensor.detach().resolve_conj().resolve_neg()
                if values.is_complex():
                    values = torch.view_as_real(values)
                fixtures[f"{key}.values"] = values.clone(memory_format=torch.contiguous_format)

        def data(shape, dtype, seed):
            tracked = dtype.is_floating_point or dtype.is_complex
            values = [((i * 5 + seed) % 15 - 7) * (0.25 if tracked else 1)
                      for i in range(math.prod(shape))]
            if dtype.is_complex:
                values = [complex(r, ((i + seed) % 5 - 2) * 0.125)
                          for i, r in enumerate(values)]
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).requires_grad_(tracked)

        for code, dtype in enumerate(dtypes[:-1]):
            if device == "cpu" and dtype == torch.complex32:
                continue
            a, b, c = (data(shape, dtype, seed) for shape, seed in
                       (((3, 2), 2), ((4, 3), 3), ((4, 2), 1)))
            ba, bb = data((2, 3, 2), dtype, 8), data((2, 4, 3), dtype, 7)
            left, right, bias = a.T, b.T, c.T
            batch_left, batch_right = ba.mT, bb.mT
            vec1, vec2, add_vec = left[:, 0], right[0], c[1]
            if dtype.is_complex:
                kwargs = dict(beta=-0.5 + 0.5j, alpha=0.75 - 0.25j)
            elif dtype.is_floating_point:
                kwargs = dict(beta=-0.5, alpha=0.75)
            elif dtype == torch.bool:
                kwargs = dict(beta=True, alpha=False)
            else:
                kwargs = dict(beta=-2, alpha=3)

            def check(name, result, inputs):
                record(f"{code}_{name}", result)
                if result.requires_grad:
                    for x in inputs:
                        x.grad = None
                    seed = torch.full_like(result, 0.625 - 0.75j if dtype.is_complex else 0.625)
                    result.backward(seed)
                    for i, x in enumerate(inputs):
                        record(f"{code}_{name}_grad{i}", x.grad)

            check("outer", torch.outer(vec1, vec2), (a, b))
            check("ger", torch.ger(vec1, vec2), (a, b))
            check("addr", torch.addr(bias, vec1, vec2, **kwargs), (a, b, c))
            af = [("addr", bias, vec1, vec2)]
            if dtype != torch.bool or device == "meta":
                check("mm", torch.mm(left, right), (a, b))
                check("mv", torch.mv(left, b[0]), (a, b))
                check("dot", torch.dot(a[:, 0], b[0]), (a, b))
                check("vdot", torch.vdot(a[:, 0], b[0]), (a, b))
                check("bmm", torch.bmm(batch_left, batch_right), (ba, bb))
                check("inner", torch.inner(left, b), (a, b))
                check("tensordot", torch.tensordot(ba, bb, dims=([0, 1], [0, 2])), (ba, bb))
                check("contract_broadcast", torch.tensordot(a[:, :1], b, dims=([1], [1])), (a, b))
                check("linalg_matmul", torch.linalg.matmul(batch_left, right), (ba, b))
                check("addmm", torch.addmm(bias, left, right, **kwargs), (a, b, c))
                check("addmv", torch.addmv(add_vec, left, b[0], **kwargs), (a, b, c))
                check("addbmm", torch.addbmm(bias, batch_left, batch_right, **kwargs), (ba, bb, c))
                check("baddbmm", torch.baddbmm(bias, batch_left, batch_right, **kwargs), (ba, bb, c))
                af.extend([("addmm", bias, left, right), ("addmv", add_vec, left, b[0]),
                           ("addbmm", bias, batch_left, batch_right),
                           ("baddbmm", bias.expand(2, 2, 4), batch_left, batch_right)])
            for name, target, x, y in af:
                destination = target.detach().clone()
                getattr(destination, name + "_")(x.detach(), y.detach(), **kwargs)
                record(f"{code}_{name}_inplace", destination)

        ones = torch.ones((2, 2), device=device)
        nan = torch.full((2, 2), float("nan"), device=device)
        record("beta_zero", torch.addmm(nan, ones, ones, beta=0))
        record("alpha_zero", torch.addmm(ones, nan, ones, alpha=0))
        record("batch_alpha_zero", torch.baddbmm(ones, nan[None], ones[None], alpha=0))
        record("addr_beta_zero", torch.addr(nan.T, ones[0], ones[0], beta=0))
        record("empty_inner", torch.addmm(ones, ones[:, :0], ones[:0, :], alpha=float("nan"), beta=2))
        record("empty_batch", torch.addbmm(ones, ones.expand(0, 2, 2), ones.expand(0, 2, 2), beta=3))
        record("zero_extent", torch.mm(ones[:, :0], ones[:0, :0]))
        x = torch.tensor([[127, -127], [-128, 121], [-121, -128]], dtype=torch.int8, device=device).T
        y = torch.tensor([[126, -123, 125], [124, 122, -126]], dtype=torch.int8, device=device).T
        record("int_mm", torch._int_mm(x, y))
        record("int_mm_empty_inner", torch._int_mm(x[:, :0], y[:0, :]))
        record("int_mm_out", torch.ops.aten._int_mm.out(x, y, out=torch.empty_like(ones, dtype=torch.int32)))
        if device == "meta":
            double = ones.double()
            record("mixed_mm", torch.mm(ones, double))
            record("mixed_bmm", torch.bmm(ones[None], double[None]))
            record("mixed_mv", torch.mv(ones, double[0]))
            record("mixed_addmm", torch.addmm(ones, ones, double))


def record_norms(fixtures):
    dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64,
              torch.complex32, torch.complex64, torch.complex128)
    real = [0., -0., 1., 4., 0., 1., -1.5, -4., 0., -1., 0.5, 2.]
    imaginary = [0., 0., 2., -1., 0., 2., -0.5, 1., 0., -2., 0.4, 3.]
    orders = (0., 1., 2., 3., -1., 0.5, 1.5, float("inf"), -float("inf"), float("nan"))
    for device in ("cpu", "meta"):
        def record(name, tensor):
            key = f"norm.{device}.{name}"
            assert tensor.device.type == device, key
            fixtures[f"{key}.meta"] = torch.tensor(
                [dtypes.index(tensor.dtype), tensor.requires_grad, tensor.is_leaf,
                 *tensor.shape, *tensor.stride()], dtype=torch.int64,
            )
            if device == "cpu":
                values = tensor.detach().resolve_conj().resolve_neg()
                if values.is_complex():
                    values = torch.view_as_real(values)
                fixtures[f"{key}.values"] = values.clone(memory_format=torch.contiguous_format)

        def data(values, shape, dtype, tracked=False):
            return torch.tensor(values, dtype=dtype, device=device).reshape(shape).requires_grad_(tracked)

        def check(name, output, *inputs, no_derivative=False, unsupported=False):
            record(name, output)
            seed = torch.full_like(output, 0.75 - 0.375j if output.is_complex() else 0.75)
            for tensor in inputs:
                tensor.grad = None
            if unsupported:
                try:
                    output.backward(seed)
                except RuntimeError as error:
                    assert "ComplexHalf" in str(error) or "dtype" in str(error) or "complex32" in str(error), (name, error)
                else:
                    raise AssertionError(name)
                return
            output.backward(seed)
            for i, tensor in enumerate(inputs):
                if no_derivative:
                    assert tensor.grad is None, name
                else:
                    record(f"{name}_grad{i}", tensor.grad)

        for code, dtype in enumerate(dtypes):
            values = [complex(a, b) for a, b in zip(real, imaginary)] if dtype.is_complex else real
            x = data(values, (3, 4), dtype, True)
            c32_cpu = dtype == torch.complex32 and device == "cpu"
            for index, order in enumerate(orders):
                y = torch.linalg.vector_norm(x.T, ord=order, dim=-1, keepdim=index % 2 == 0)
                check(f"{code}_vector{index}", y, x, no_derivative=order == 0,
                      unsupported=c32_cpu and order == 2)
            wide = torch.complex128 if dtype.is_complex else torch.float64
            check(f"{code}_widen", torch.linalg.vector_norm(x, 1.5, dtype=wide), x)
            check(f"{code}_whole", torch.linalg.norm(x.T, keepdim=True), x, unsupported=c32_cpu)
            for index, order in enumerate((1., -1., float("inf"), -float("inf"))):
                check(f"{code}_matrix{index}", torch.linalg.matrix_norm(x.T, ord=order, dim=(1, 0),
                                                                        keepdim=index % 2 == 0), x)
            check(f"{code}_fro", torch.linalg.norm(x.T, ord="fro", dim=(1, 0)), x, unsupported=c32_cpu)
            check(f"{code}_legacy", torch.ops.aten.norm.ScalarOpt_dim(x.T, 1.5, [0], False), x)
            check(f"{code}_dist", torch.dist(x.T, x.T / 2 if not c32_cpu else x.T * 0.5, p=1.5), x)
            check(f"{code}_pairwise", torch.pairwise_distance(x.T, x.T * 0.5, p=1.5, eps=0.125, keepdim=True), x)
            if dtype != torch.complex32:
                for label, order, cap in (("two", 2., 2.), ("inf", float("inf"), 1.5), ("one", 1., 0.)):
                    check(f"{code}_renorm_{label}", torch.renorm(x.T, order, 1, cap), x)
                record(f"{code}_renorm_inplace", x.detach().clone().T.renorm_(2., 1, 2.))
            if dtype.is_floating_point:
                y = data([1., -2., 3.], (1, 3), dtype, True)
                check(f"{code}_cosine", torch.cosine_similarity(x.T, y, dim=-1, eps=0.25), x, y)

        a = data([1, -2], (2,), torch.int64)
        b = data([0, 2], (2,), torch.int64)
        record("integral_pairwise", torch.pairwise_distance(a, b, p=2, eps=0.5))
        x = data([0., 1e-4, 1, 2], (2, 2), torch.float32, True)
        y = data([1., 2.], (1, 2), torch.float64, True)
        check("cosine_clamped", torch.cosine_similarity(x, y, dim=-1, eps=0.25), x, y)
        record("empty", torch.linalg.vector_norm(torch.empty((2, 0), device=device), dim=1))
        record("scalar", torch.linalg.vector_norm(data([1e30], (), torch.float32), 2))
        record("singleton_axis", torch.linalg.vector_norm(data([1e30, 0., 4.], (3, 1), torch.float32), 2,
                                                         dim=1, keepdim=True))
        dest = torch.empty((2,), dtype=torch.float64, device=device)
        record("vector_out", torch.linalg.vector_norm(x.detach(), 1., dim=1, dtype=torch.float64, out=dest))
        record("renorm_out", torch.renorm(x.detach(), 2., 1, 1., out=torch.empty_like(x)))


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
    record(
        fixtures, "cat_strided",
        lambda input, other, empty: torch.cat((input.T, empty, other.T), dim=-1),
        layout=True, input=torch.randn(3, 4), other=torch.randn(2, 4), empty=torch.empty(0),
    )
    record(
        fixtures, "split_and_stack",
        lambda input: torch.stack(input.T.split((1, 0, 1, 1), dim=-1)[2].unbind(0), dim=-1),
        layout=True, input=torch.randn(3, 4),
    )
    record(
        fixtures, "chunk_view", lambda input: input.T.chunk(4, dim=-1)[-1],
        layout=True, input=torch.randn(6, 3),
    )

    record_mutation_checks(fixtures)
    record_dtypes(fixtures)
    record_complex(fixtures)
    record_meta(fixtures)
    record_views(fixtures)
    record_reductions(fixtures)
    record_ordering(fixtures)
    record_selection(fixtures)
    record_masks(fixtures)
    record_advanced_index(fixtures)
    record_indexed_reductions(fixtures)
    record_comparisons(fixtures)
    record_arithmetic(fixtures)
    record_power(fixtures)
    record_transcendental(fixtures)
    record_matrix_products(fixtures)
    record_norms(fixtures)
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
        dtype_roundtrip = Path(directory) / "rust-dtypes.safetensors"
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "dtypes",
             "pytorch_dtype_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path),
                 "RUTORCH_DTYPE_ROUNDTRIP": str(dtype_roundtrip)},
            check=True,
        )
        decoded = load_file(dtype_roundtrip)
        for i in range(10):
            key = f"dtype.payload.{i}"
            if fixtures[key].dtype in (torch.float16, torch.bfloat16):
                torch.testing.assert_close(decoded[key].view(torch.int16), fixtures[key].view(torch.int16))
            else:
                torch.testing.assert_close(decoded[key], fixtures[key], rtol=0, atol=0)
        cx_roundtrip = Path(directory) / "rust-complex.safetensors"
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "complex",
             "pytorch_complex_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path),
                 "RUTORCH_COMPLEX_ROUNDTRIP": str(cx_roundtrip)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "meta",
             "pytorch_meta_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "views",
             "pytorch_view_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "reductions",
             "pytorch_reduction_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "ordering",
             "pytorch_ordering_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "selection",
             "pytorch_selection_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "masks",
             "pytorch_mask_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "advanced_index",
             "pytorch_advanced_index_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "indexed_reduce",
             "pytorch_indexed_reduction_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "compare",
             "pytorch_comparison_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "arithmetic",
             "pytorch_arithmetic_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "power",
             "pytorch_power_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "transcendental",
             "pytorch_transcendental_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "blas",
             "pytorch_matrix_product_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "--offline", "--locked", "--test", "norm",
             "pytorch_norm_parity", "--", "--ignored"],
            cwd=project,
            env={**os.environ, "RUTORCH_OPERATOR_FIXTURES": str(path)},
            check=True,
        )
        decoded = load_file(cx_roundtrip)
        key = "cx.checkpoint.c64"
        torch.testing.assert_close(torch.view_as_real(decoded[key]).view(torch.int32),
                                   torch.view_as_real(fixtures[key].conj().resolve_conj()).view(torch.int32))
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.endswith('.output') and not key.startswith('dtype.') for key in fixtures)} operator cases")
    print(f"PyTorch {torch.__version__} parity passed for the in-place sequence and {sum(key.endswith('.rejected') for key in fixtures)} saved-version cases")
    print(f"PyTorch {torch.__version__} parity passed for promotion across 13 dtypes, reduced-precision kernels, complex and mixed-dtype autograd, and typed checkpoints")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('meta.') for key in fixtures)} Meta cases")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('views.') and key.endswith('.meta') for key in fixtures)} CPU and Meta view and join outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('reduce.') and key.endswith('.meta') for key in fixtures)} CPU and Meta reduction outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('order.') and key.endswith('.meta') for key in fixtures)} CPU and Meta ordering and scan outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('select.') and key.endswith('.meta') for key in fixtures)} CPU and Meta indexed and quantile outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('mask.') and key.endswith('.meta') for key in fixtures)} CPU and Meta mask and nonzero outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('advanced.') and key.endswith('.meta') for key in fixtures)} CPU and Meta advanced index outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('indexed_reduce.') and key.endswith('.meta') for key in fixtures)} CPU and Meta scatter and index reduction outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('compare.') and key.endswith('.meta') for key in fixtures)} CPU and Meta comparison, classification, and bitwise outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('arithmetic.') and key.endswith('.meta') for key in fixtures)} CPU and Meta elementwise arithmetic outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('power.') and key.endswith('.meta') for key in fixtures)} CPU and Meta power and root outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('transcendental.') and key.endswith('.meta') for key in fixtures)} CPU and Meta transcendental outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('matrix.') and key.endswith('.meta') for key in fixtures)} CPU and Meta matrix product outputs")
    print(f"PyTorch {torch.__version__} parity passed for {sum(key.startswith('norm.') and key.endswith('.meta') for key in fixtures)} CPU and Meta norm and distance outputs")


if __name__ == "__main__":
    main()
