"""PyTorch-style Python entry point for the checkpoint tensor operations.

Tensor values, views, writes and gradients live in the Rust dispatcher. This
entry point covers strided CPU and Meta tensors and uses a Rust-only session.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
import random
import warnings

from checkpoint1 import DispatchError, Session


class DType(str):
    @property
    def is_floating_point(self):
        return self.startswith("float") or self == "bfloat16"

    @property
    def is_complex(self):
        return self.startswith("complex")


class Device(str):
    @property
    def type(self):
        return self.partition(":")[0]


def _shape(args):
    return tuple(args[0]) if len(args) == 1 and isinstance(args[0], (tuple, list)) else tuple(args)


def _flatten(value):
    if isinstance(value, range):
        value = list(value)
    if not isinstance(value, (list, tuple)):
        return (), [value]
    if not value:
        return (0,), []
    first, _ = _flatten(value[0])
    values = []
    for item in value:
        shape, flat = _flatten(item)
        if shape != first:
            raise ValueError("tensor data must have a consistent shape")
        values.extend(flat)
    return (len(value), *first), values


class Tensor:
    def __init__(self, runtime, handle):
        self._runtime = runtime
        self._handle = handle

    def _call(self, name, *args):
        return self._runtime.call(name, self, *args)

    def _metadata(self):
        return self._handle.session.inspect(self._handle, metadata_only=True)

    @property
    def shape(self):
        return self._metadata().shape

    @property
    def dtype(self):
        return DType(self._handle.dtype)

    @property
    def device(self):
        return Device(self._handle.device)

    @property
    def requires_grad(self):
        return self._metadata().requires_grad

    @requires_grad.setter
    def requires_grad(self, enabled):
        self._handle.session.set_requires_grad(self._handle, enabled)

    @property
    def is_leaf(self):
        return self._handle.session.is_leaf(self._handle)

    @property
    def _version(self):
        return self._metadata().version

    @property
    def grad(self):
        grad = self._handle.grad
        return None if grad is None else Tensor(self._runtime, grad)

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def dim(self):
        return len(self.shape)

    def stride(self, dim=None):
        strides = self._metadata().strides
        return strides if dim is None else strides[dim]

    def is_contiguous(self):
        return self._metadata().is_contiguous

    def shares_storage(self, other):
        return self._handle.shares_storage(other._handle)

    def is_view_of(self, base):
        return self._handle.session.is_view_of(self._handle, base._handle)

    def tolist(self):
        if self.device == "meta":
            raise RuntimeError("cannot copy values out of a meta tensor")
        state = self._handle.inspect()
        values = iter(state.values)

        def materialize(shape):
            if not shape:
                return next(values)
            return [materialize(shape[1:]) for _ in range(shape[0])]

        return materialize(state.shape)

    def item(self):
        state = self._handle.inspect()
        if len(state.values) != 1:
            raise RuntimeError("item requires exactly one CPU value")
        return state.values[0]

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        state = self._handle.inspect()
        if self.device == "meta":
            raise RuntimeError("cannot copy values out of a meta tensor")
        kind = dtype or ("float32" if self.dtype == "bfloat16" else str(self.dtype))
        array = np.array(state.values, dtype=kind).reshape(state.shape)
        return array.copy() if copy else array

    def __getitem__(self, key):
        result = self
        dimension = 0
        for index in key if isinstance(key, tuple) else (key,):
            if isinstance(index, int):
                result = result._call("select.int", dimension, index)
            elif isinstance(index, slice):
                result = result._call("slice.Tensor", dimension, index.start, index.stop,
                                      1 if index.step is None else index.step)
                dimension += 1
            else:
                raise TypeError("only integer and slice indexing is supported")
        return result

    def __setitem__(self, key, value):
        target = self[key]
        if not isinstance(value, Tensor):
            value = self._runtime.tensor(value, dtype=self.dtype, device=self.device)
        target.copy_(value)

    def select(self, dim, index):
        return self._call("select.int", dim, index)

    def reshape(self, *shape):
        return self._call("reshape", _shape(shape))

    def view(self, *shape):
        return self._call("view", _shape(shape))

    def view_as(self, other):
        return self.view(other.shape)

    def expand(self, *shape):
        return self._call("expand", _shape(shape))

    def expand_as(self, other):
        return self.expand(other.shape)

    def transpose(self, dim0, dim1):
        return self._call("transpose.int", dim0, dim1)

    def transpose_(self, dim0, dim1):
        return self._call("transpose_", dim0, dim1)

    swapaxes = swapdims = transpose
    swapaxes_ = swapdims_ = transpose_

    @property
    def T(self):
        return self.permute(tuple(reversed(range(self.dim()))))

    def t(self):
        return self.transpose(0, 1) if self.dim() == 2 else self

    def permute(self, *dims):
        return self._call("permute", _shape(dims))

    def movedim(self, source, destination):
        rank = self.dim()
        axes = list(range(rank))
        axes.insert(destination % rank, axes.pop(source % rank))
        return self.permute(axes)

    def unsqueeze(self, dim):
        return self._call("unsqueeze", dim)

    def clone(self):
        return self._call("clone")

    def contiguous(self):
        return self._call("contiguous")

    def conj(self):
        return self._call("conj")

    def detach(self):
        return self._call("detach")

    def to(self, dtype):
        return self._call("to.dtype", dtype)

    def bool(self):
        return self.to("bool")

    def cpu(self):
        if self.device != "cpu":
            raise RuntimeError("cannot copy values out of a meta tensor")
        return self

    def copy_(self, source):
        return self._call("copy_", source)

    def zero_(self):
        return self._call("zero_")

    def add(self, other, *, alpha=1):
        return self._runtime.add(self, other, alpha=alpha)

    __add__ = __radd__ = add

    def add_(self, other, *, alpha=1):
        overload = "Tensor" if isinstance(other, Tensor) else "Scalar"
        return self._call("add_." + overload, other, alpha)

    def matmul(self, other):
        return self._runtime.matmul(self, other)

    __matmul__ = matmul

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        return self._runtime.sum(self, dim, keepdim, dtype=dtype)

    def backward(self, gradient=None, *, retain_graph=False):
        self._handle.backward(None if gradient is None else gradient._handle, retain_graph=retain_graph)


class Runtime:
    """Owns the Rust process and exposes the checkpoint's Python operations."""

    Tensor = Tensor
    dtype = DType
    device = Device
    bool = DType("bool")
    uint8 = DType("uint8")
    int8, int16, int32, int64 = map(DType, ("int8", "int16", "int32", "int64"))
    half = float16 = DType("float16")
    bfloat16 = DType("bfloat16")
    float = float32 = DType("float32")
    double = float64 = DType("float64")
    complex32 = DType("complex32")
    cfloat = complex64 = DType("complex64")
    cdouble = complex128 = DType("complex128")

    def __init__(self, executable: Path, *, seed=0):
        self.session = Session(executable)
        self._record_grad = ContextVar("rutorch_record_grad", default=True)
        self._random = random.Random(seed)
        self.autograd = _Autograd()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.session.__exit__(*exception)

    @contextmanager
    def no_grad(self):
        token = self._record_grad.set(False)
        try:
            yield
        finally:
            self._record_grad.reset(token)

    def call(self, name, *args):
        inputs = [arg._handle if isinstance(arg, Tensor) else arg for arg in args]
        try:
            result = self.session.call("aten::" + name, *inputs, record_grad=self._record_grad.get())
        except DispatchError as error:
            if name in ("transpose.int", "transpose_", "select.int") and str(error) == "dimension index is out of range":
                raise IndexError("Dimension out of range") from error
            raise
        for arg in args:
            if isinstance(arg, Tensor) and arg._handle is result:
                return arg
        return Tensor(self, result)

    def tensor(self, data, *, dtype=None, device="cpu", requires_grad=False):
        shape, values = _flatten(data)
        if dtype is None:
            if any(isinstance(value, complex) for value in values):
                dtype = self.complex64
            elif not values or any(isinstance(value, float) for value in values):
                dtype = self.float32
            elif all(isinstance(value, bool) for value in values):
                dtype = self.bool
            else:
                dtype = self.int64
        return Tensor(self, self.session.tensor(values, shape, dtype=dtype, device=device,
                                                requires_grad=requires_grad))

    def full(self, shape, value, *, dtype="float32", device="cpu", requires_grad=False):
        return Tensor(self, self.session.full(shape, value, dtype=dtype, device=device,
                                              requires_grad=requires_grad))

    def empty(self, *shape, **options):
        return self.full(_shape(shape), 0, **options)

    zeros = empty

    def ones(self, *shape, **options):
        return self.full(_shape(shape), 1, **options)

    def empty_like(self, tensor):
        return self.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)

    def _random_tensor(self, shape, draw, dtype, device, requires_grad):
        if Device(device).type == "meta":
            return self.empty(shape, dtype=dtype, device=device, requires_grad=requires_grad)
        if DType(dtype).is_complex:
            values = (complex(draw(), draw()) for _ in range(math.prod(shape)))
        else:
            values = (draw() for _ in range(math.prod(shape)))
        return Tensor(self, self.session.tensor(values, shape, dtype=dtype, device=device,
                                                requires_grad=requires_grad))

    def randn(self, *shape, dtype="float32", device="cpu", requires_grad=False):
        return self._random_tensor(_shape(shape), lambda: self._random.gauss(0, 1),
                                   dtype, device, requires_grad)

    def rand(self, *shape, dtype="float32", device="cpu", requires_grad=False):
        return self._random_tensor(_shape(shape), self._random.random, dtype, device, requires_grad)

    def arange(self, end, *, dtype="int64", device="cpu"):
        return self.tensor(range(end), dtype=dtype, device=device)

    def transpose(self, tensor, dim0, dim1):
        return tensor.transpose(dim0, dim1)

    swapaxes = swapdims = transpose

    def _out(self, name, args, out):
        previous = out.shape
        result = self.call(name, *args)
        if math.prod(previous) and out.shape != previous:
            warnings.warn("An output with one or more elements was resized", stacklevel=3)
        return result

    def add(self, left, right, *, alpha=1, out=None):
        scalar = not isinstance(right, Tensor)
        if out is None:
            return self.call("add.Scalar" if scalar else "add.Tensor", left, right, alpha)
        return self._out("add.Scalar_out" if scalar else "add.out", (left, right, out, alpha), out)

    def matmul(self, left, right, *, out=None):
        if out is None:
            return self.call("matmul", left, right)
        return self._out("matmul.out", (left, right, out), out)

    def sum(self, tensor, dim=None, keepdim=False, *, dtype=None, out=None):
        if dim is None and not keepdim:
            if out is None:
                return self.call("sum", tensor, dtype)
            return self._out("sum.out", (tensor, out, dtype), out)
        dims = (dim,) if isinstance(dim, int) else (() if dim is None else dim)
        if out is None:
            return self.call("sum.dim_IntList", tensor, dims, keepdim, dtype)
        return self._out("sum.IntList_out", (tensor, dims, keepdim, out, dtype), out)


class _Autograd:
    @staticmethod
    def grad(output, input, grad_outputs=None, *, create_graph=False):
        output_gradient = None if grad_outputs is None else grad_outputs._handle
        result = output._handle.gradient_with_graph(input._handle, output_gradient)
        tensor = Tensor(output._runtime, result)
        return (tensor if create_graph else tensor.detach(),)
