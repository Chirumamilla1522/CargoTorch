"""PyTorch-style Python entry point for the checkpoint tensor operations.

Tensor values, views, writes and gradients live in the Rust dispatcher. This
entry point covers strided CPU and Meta tensors and uses a Rust-only session.
"""

from collections import namedtuple
from contextlib import contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
import random
import warnings

from checkpoint1 import DispatchError, Session


OrderedResult = namedtuple("OrderedResult", ("values", "indices"))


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


def _unary(name):
    def apply(tensor):
        return tensor._call(name)
    return apply


def _pointwise(name):
    def apply(tensor, other):
        overload = "Tensor" if isinstance(other, Tensor) else "Scalar"
        return tensor._call(f"{name}.{overload}", other)
    return apply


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
        indices = []
        for index in key if isinstance(key, tuple) else (key,):
            if isinstance(index, int):
                result = result._call("select.int", dimension, index)
            elif isinstance(index, slice):
                result = result._call("slice.Tensor", dimension, index.start, index.stop,
                                      1 if index.step is None else index.step)
                indices.append(None)
                dimension += 1
            elif isinstance(index, Tensor):
                indices.append(index)
                dimension += index.dim() if index.dtype in ("bool", "uint8") else 1
            else:
                raise TypeError("expected an integer, slice, or index tensor")
        return result.index(indices) if any(index is not None for index in indices) else result

    def __setitem__(self, key, value):
        if isinstance(key, Tensor):
            if not isinstance(value, Tensor):
                value = self._runtime.tensor(value, dtype=self.dtype, device=self.device)
            self.index_put_((key,), value)
            return
        if isinstance(key, tuple) and any(isinstance(index, Tensor) for index in key):
            raise TypeError("use index_put_ to assign with multiple tensor indices")
        target = self[key]
        if not isinstance(value, Tensor):
            value = self._runtime.tensor(value, dtype=self.dtype, device=self.device)
        target.copy_(value)

    def select(self, dim, index):
        return self._call("select.int", dim, index)

    def index(self, indices):
        return self._call("index.Tensor", indices)

    def index_put(self, indices, values, *, accumulate=False):
        return self._call("index_put", indices, values, accumulate)

    def index_put_(self, indices, values, *, accumulate=False):
        return self._call("index_put_", indices, values, accumulate)

    def take(self, index):
        return self._call("take", index)

    def put(self, index, source, *, accumulate=False):
        return self._call("put", index, source, accumulate)

    def put_(self, index, source, *, accumulate=False):
        return self._call("put_", index, source, accumulate)

    def gather(self, dim, index):
        return self._call("gather", dim, index)

    def take_along_dim(self, indices, dim=None):
        return self._call("take_along_dim", indices, dim)

    def index_select(self, dim, index):
        return self._call("index_select", dim, index)

    def index_add(self, dim, index, source, *, alpha=1):
        return self._call("index_add", dim, index, source, alpha)

    def index_copy(self, dim, index, source):
        return self._call("index_copy", dim, index, source)

    def index_fill(self, dim, index, value):
        return self._call("index_fill.int_Scalar", dim, index, value)

    def scatter(self, dim, index, source):
        overload = "src" if isinstance(source, Tensor) else "value"
        return self._call(f"scatter.{overload}", dim, index, source)

    def scatter_add(self, dim, index, source):
        return self._call("scatter_add", dim, index, source)

    def scatter_reduce(self, dim, index, source, reduce, *, include_self=True):
        return self._call("scatter_reduce.two", dim, index, source, reduce, include_self)

    def scatter_reduce_(self, dim, index, source, reduce, *, include_self=True):
        return self._call("scatter_reduce_.two", dim, index, source, reduce, include_self)

    def index_reduce(self, dim, index, source, reduce, *, include_self=True):
        return self._call("index_reduce", dim, index, source, reduce, include_self)

    def masked_fill(self, mask, value):
        overload = "Tensor" if isinstance(value, Tensor) else "Scalar"
        return self._call(f"masked_fill.{overload}", mask, value)

    def masked_fill_(self, mask, value):
        return self._call("masked_fill_.Scalar", mask, value)

    def masked_select(self, mask):
        return self._call("masked_select", mask)

    def masked_scatter(self, mask, source):
        return self._call("masked_scatter", mask, source)

    def masked_scatter_(self, mask, source):
        return self._call("masked_scatter_", mask, source)

    def nonzero(self, *, as_tuple=False):
        return self._call("where" if as_tuple else "nonzero")

    def nonzero_static(self, *, size, fill_value=-1):
        return self._call("nonzero_static", size, fill_value)

    def sort(self, dim=-1, descending=False, *, stable=None):
        result = (self._call("sort", dim, descending) if stable is None
                  else self._call("sort.stable", dim, descending, stable))
        return OrderedResult(*result)

    def argsort(self, dim=-1, descending=False, *, stable=None):
        if stable is None:
            return self._call("argsort", dim, descending)
        return self._call("argsort.stable", dim, descending, stable)

    def topk(self, k, dim=-1, largest=True, sorted=True):
        return OrderedResult(*self._call("topk", k, dim, largest, sorted))

    def kthvalue(self, k, dim=-1, keepdim=False):
        return OrderedResult(*self._call("kthvalue", k, dim, keepdim))

    def median(self, dim=None, keepdim=False):
        if dim is None:
            return self._call("median")
        return OrderedResult(*self._call("median.dim", dim, keepdim))

    def nanmedian(self, dim=None, keepdim=False):
        if dim is None:
            return self._call("nanmedian")
        return OrderedResult(*self._call("nanmedian.dim", dim, keepdim))

    def cummax(self, dim):
        return OrderedResult(*self._call("cummax", dim))

    def cummin(self, dim):
        return OrderedResult(*self._call("cummin", dim))

    def cumsum(self, dim, *, dtype=None):
        return self._call("cumsum", dim, dtype)

    def cumprod(self, dim, *, dtype=None):
        return self._call("cumprod", dim, dtype)

    def logcumsumexp(self, dim):
        return self._call("logcumsumexp", dim)

    def as_strided(self, size, stride, storage_offset=None):
        return self._call("as_strided", size, stride, storage_offset)

    def narrow(self, dim, start, length):
        return self._call("narrow", dim, start, length)

    def flatten(self, start_dim=0, end_dim=-1):
        return self._call("flatten.using_ints", start_dim, end_dim)

    def diagonal(self, offset=0, dim1=0, dim2=1):
        return self._call("diagonal", offset, dim1, dim2)

    def unfold(self, dimension, size, step):
        return self._call("unfold", dimension, size, step)

    def squeeze(self, dim=None):
        if dim is None:
            return self._call("squeeze")
        if isinstance(dim, int):
            return self._call("squeeze.dim", dim)
        return self._call("squeeze.dims", dim)

    def split(self, split_size_or_sections, dim=0):
        overload = "split.Tensor" if isinstance(split_size_or_sections, int) else "split_with_sizes"
        return self._call(overload, split_size_or_sections, dim)

    def chunk(self, chunks, dim=0):
        return self._call("chunk", chunks, dim)

    def tensor_split(self, indices_or_sections, dim=0):
        overload = "sections" if isinstance(indices_or_sections, int) else "indices"
        return self._call(f"tensor_split.{overload}", indices_or_sections, dim)

    def unbind(self, dim=0):
        return self._call("unbind.int", dim)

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
        return self._call("movedim.intlist", _dimensions(source), _dimensions(destination))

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

    def to(self, dtype=None, *, device=None, copy=False):
        if device is None and dtype is not None and Device(str(dtype)).type in ("cpu", "meta", "cuda", "mps"):
            device, dtype = dtype, None
        if device is None:
            return self._call("to.dtype", dtype, copy)
        return self._call("to.device", device, dtype, copy)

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

    def sub(self, other, *, alpha=1):
        return self._runtime.sub(self, other, alpha=alpha)

    __sub__ = sub
    mul = __mul__ = _pointwise("mul")
    div = __truediv__ = _pointwise("div")
    eq = _pointwise("eq")
    ne = _pointwise("ne")
    lt = _pointwise("lt")
    le = _pointwise("le")
    gt = _pointwise("gt")
    ge = _pointwise("ge")
    exp = _unary("exp")
    log = _unary("log")
    sqrt = _unary("sqrt")
    square = _unary("square")
    sigmoid = _unary("sigmoid")
    tanh = _unary("tanh")
    isnan = _unary("isnan")
    isinf = _unary("isinf")
    isfinite = _unary("isfinite")
    signbit = _unary("signbit")
    logical_not = _unary("logical_not")
    min = _unary("min")
    max = _unary("max")

    def matmul(self, other):
        return self._runtime.matmul(self, other)

    __matmul__ = matmul

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        return self._runtime.sum(self, dim, keepdim, dtype=dtype)

    def mean(self, dim=None, keepdim=False, *, dtype=None):
        if dim is None and not keepdim:
            return self._call("mean", dtype)
        return self._call("mean.dim", _dimensions(dim), keepdim, dtype)

    def prod(self, dim=None, keepdim=False, *, dtype=None):
        if dim is None:
            return self._call("prod", dtype)
        return self._call("prod.dim_int", dim, keepdim, dtype)

    def all(self, dim=None, keepdim=False):
        return self._call("all") if dim is None else self._call("all.dims", _dimensions(dim), keepdim)

    def any(self, dim=None, keepdim=False):
        return self._call("any") if dim is None else self._call("any.dims", _dimensions(dim), keepdim)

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
        inputs = [_wire_argument(arg) for arg in args]
        try:
            result = self.session.call("aten::" + name, *inputs, record_grad=self._record_grad.get())
        except DispatchError as error:
            if name in ("transpose.int", "transpose_", "select.int") and str(error) == "dimension index is out of range":
                raise IndexError("Dimension out of range") from error
            raise
        if isinstance(result, tuple):
            return tuple(Tensor(self, handle) for handle in result)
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

    def full(self, shape, value, *, dtype=None, device="cpu", requires_grad=False):
        if dtype is None:
            dtype = {bool: self.bool, int: self.int64, float: self.float32,
                     complex: self.complex64}.get(type(value), self.float32)
        return self.call("full", shape, value, dtype, device, requires_grad)

    def empty(self, *shape, dtype="float32", device="cpu", requires_grad=False):
        return self.call("empty.memory_format", _shape(shape), dtype, device, requires_grad)

    def zeros(self, *shape, dtype="float32", device="cpu", requires_grad=False):
        return self.call("zeros", _shape(shape), dtype, device, requires_grad)

    def ones(self, *shape, dtype="float32", device="cpu", requires_grad=False):
        return self.call("ones", _shape(shape), dtype, device, requires_grad)

    def empty_strided(self, shape, strides, *, dtype="float32", device="cpu", requires_grad=False):
        return self.call("empty_strided", shape, strides, dtype, device, requires_grad)

    def empty_like(self, tensor, *, dtype=None, device=None, requires_grad=False):
        return self.call("empty_like", tensor, dtype, device, requires_grad)

    def zeros_like(self, tensor, *, dtype=None, device=None, requires_grad=False):
        return self.call("zeros_like", tensor, dtype, device, requires_grad)

    def ones_like(self, tensor, *, dtype=None, device=None, requires_grad=False):
        return self.call("ones_like", tensor, dtype, device, requires_grad)

    def full_like(self, tensor, value, *, dtype=None, device=None, requires_grad=False):
        return self.call("full_like", tensor, value, dtype, device, requires_grad)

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

    def where(self, condition, *choices):
        if not choices:
            return self.call("where", condition)
        left, right = choices
        overload = ("self" if isinstance(right, Tensor) else "ScalarOther") if isinstance(left, Tensor) else (
            "ScalarSelf" if isinstance(right, Tensor) else "Scalar")
        return self.call(f"where.{overload}", condition, left, right)

    def cat(self, tensors, dim=0):
        return self.call("cat", tensors, dim)

    def stack(self, tensors, dim=0):
        return self.call("stack", tensors, dim)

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

    def sub(self, left, right, *, alpha=1):
        overload = "Tensor" if isinstance(right, Tensor) else "Scalar"
        return self.call(f"sub.{overload}", left, right, alpha)

    def mul(self, left, right):
        return left.mul(right)

    def div(self, left, right):
        return left.div(right)

    def matmul(self, left, right, *, out=None):
        if out is None:
            return self.call("matmul", left, right)
        return self._out("matmul.out", (left, right, out), out)

    def sum(self, tensor, dim=None, keepdim=False, *, dtype=None, out=None):
        if dim is None and not keepdim:
            if out is None:
                return self.call("sum", tensor, dtype)
            return self._out("sum.out", (tensor, out, dtype), out)
        dims = _dimensions(dim)
        if out is None:
            return self.call("sum.dim_IntList", tensor, dims, keepdim, dtype)
        return self._out("sum.IntList_out", (tensor, dims, keepdim, out, dtype), out)


def _dimensions(dim):
    return (dim,) if isinstance(dim, int) else (() if dim is None else dim)


def _wire_argument(arg):
    if isinstance(arg, Tensor):
        return arg._handle
    if isinstance(arg, (tuple, list)):
        return [item._handle if isinstance(item, Tensor) else item for item in arg]
    return arg


class _Autograd:
    @staticmethod
    def grad(output, input, grad_outputs=None, *, create_graph=False):
        output_gradient = None if grad_outputs is None else grad_outputs._handle
        result = output._handle.gradient_with_graph(input._handle, output_gradient)
        tensor = Tensor(output._runtime, result)
        return (tensor if create_graph else tensor.detach(),)
