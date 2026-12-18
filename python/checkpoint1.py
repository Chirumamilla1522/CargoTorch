"""Python driver for the Rust CPU and Meta dispatcher."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
from threading import RLock


@dataclass(frozen=True)
class TensorState:
    shape: tuple
    strides: tuple
    offset: int
    version: int
    requires_grad: bool
    is_contiguous: bool
    is_conj: bool
    values: tuple


@dataclass(frozen=True)
class Tensor:
    session: "Session"
    handle: str
    dtype: str
    device: str

    def inspect(self):
        return self.session.inspect(self)

    def backward(self, gradient=None, *, retain_graph=False):
        self.session.backward(self, gradient, retain_graph=retain_graph)

    def release(self):
        self.session.release(self)

    def shares_storage(self, other):
        return self.session.shares_storage(self, other)

    def gradient_with_graph(self, input, gradient=None):
        return self.session.gradient_with_graph(self, input, gradient)

    @property
    def grad(self):
        return self.session.gradient(self)


class DispatchError(RuntimeError):
    pass


class Session:
    """The child process owns each tensor handle until it is released or the session closes."""

    def __init__(self, executable: Path, *, allow_fallback=False):
        self.allow_fallback = allow_fallback
        self.trace = []
        self._lock = RLock()
        self._process = subprocess.Popen(
            [str(executable.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self._lock:
            self._process.stdin.close()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            finally:
                self._process.stdout.close()

    def _request(self, *fields):
        tokens = [str(field) for field in fields]
        if any(any(delimiter in token for delimiter in "\t\r\n") for token in tokens):
            raise ValueError("invalid characters in dispatcher arguments")
        with self._lock:
            if self._process.stdin.closed:
                raise DispatchError("tensor session is closed")
            self._process.stdin.write("\t".join(tokens) + "\n")
            self._process.stdin.flush()
            reply = self._process.stdout.readline()
        if not reply:
            raise DispatchError("Rust dispatcher closed unexpectedly")
        status, payload = reply.rstrip("\n").split("\t", 1)
        if status == "error":
            raise DispatchError(payload)
        return status, payload

    def _success(self, *fields):
        status, payload = self._request(*fields)
        if status != "ok":
            raise DispatchError(payload)
        return payload

    def _handle(self, tensor):
        if tensor.session is not self:
            raise ValueError("tensor belongs to a different session")
        return tensor.handle

    def tensor(self, values, shape, *, requires_grad=False, dtype="float32", device="cpu"):
        dimensions = ",".join(map(str, shape))
        data = ",".join(map(_scalar_text, values))
        return self._tensor(self._success("new", dimensions, data, int(requires_grad), dtype, device))

    def full(self, shape, value, *, requires_grad=False, dtype="float32", device="cpu"):
        dimensions = ",".join(map(str, shape))
        return self._tensor(self._success("full", dimensions, _scalar_text(value), int(requires_grad), dtype, device))

    def is_leaf(self, tensor):
        return self._success("is_leaf", self._handle(tensor)) == "1"

    def set_requires_grad(self, tensor, enabled):
        self._success("requires_grad", self._handle(tensor), int(enabled))

    def is_view_of(self, view, base):
        return self._success("is_view_of", self._handle(view), self._handle(base)) == "1"

    def inspect(self, tensor, *, metadata_only=False):
        shape, strides, offset, version, tracked, contiguous, conjugate, values = (
            self._success("metadata" if metadata_only else "inspect", self._handle(tensor)).split("\t")
        )
        return TensorState(
            _numbers(shape, int), _numbers(strides, int), int(offset), int(version),
            tracked == "1", contiguous == "1", conjugate == "1",
            _numbers(values, _value_decoder(tensor.dtype)),
        )

    def backward(self, tensor, gradient=None, *, retain_graph=False):
        seed = self._handle(gradient) if gradient is not None else ""
        self._success("backward", self._handle(tensor), seed, int(retain_graph))

    def release(self, tensor):
        self._success("release", self._handle(tensor))

    def shares_storage(self, left, right):
        return self._success("shares_storage", self._handle(left), self._handle(right)) == "1"

    def gradient(self, tensor):
        reply = self._success("grad", self._handle(tensor))
        return self._tensor(reply) if reply else None

    def gradient_with_graph(self, tensor, input, gradient=None):
        seed = self._handle(gradient) if gradient is not None else ""
        return self._tensor(self._success("differentiate", self._handle(tensor), self._handle(input), seed))

    def _tensor(self, description):
        handle, dtype, device = description.split("\t")
        return Tensor(self, handle, dtype, device)

    def call(self, operator, *args, record_grad=True):
        # Serialize each call, including a possible snapshot fallback and its trace.
        with self._lock:
            return self._call(operator, args, record_grad)

    def _call(self, operator, args, record_grad):
        fields = [self._dispatch_arg(arg) for arg in args]
        input_tensor = next((arg for arg in args if isinstance(arg, Tensor)), None)
        entry = {"operator": operator, "layout": "strided"}
        if input_tensor is not None:
            entry.update(device=input_tensor.device, dtype=input_tensor.dtype)
        try:
            status, handle = self._request("dispatch", operator, int(record_grad), *fields)
        except DispatchError:
            self.trace.append({**entry, "implementation": "rust", "status": "error"})
            raise
        if status == "ok":
            if handle.startswith("many\t"):
                descriptions = handle.split("\t", 1)[1]
                outputs = tuple(self._tensor(item) for item in descriptions.split(";")) if descriptions else ()
                self.trace.append({**entry, "implementation": "rust", "status": "passed",
                                   "outputs": [{"device": value.device, "dtype": value.dtype}
                                               for value in outputs]})
                return outputs
            output = self._tensor(handle)
            self.trace.append({**entry, "device": output.device, "dtype": output.dtype,
                               "implementation": "rust", "status": "passed"})
            for arg in args:
                if isinstance(arg, Tensor) and arg.handle == output.handle:
                    return arg
            return output
        if status != "missing":
            raise DispatchError(f"unrecognized dispatcher response {status}")
        if not self.allow_fallback:
            self.trace.append({**entry, "implementation": "none", "status": "blocked"})
            raise DispatchError(f"{operator} is unavailable in Rust-only mode")

        try:
            output = self._fallback(operator, args)
        except DispatchError:
            self.trace.append({**entry, "implementation": "none", "status": "blocked"})
            raise
        self.trace.append({**entry, "implementation": "libtorch", "status": "passed"})
        return output

    def _dispatch_arg(self, arg):
        if isinstance(arg, Tensor):
            return self._handle(arg)
        if isinstance(arg, (tuple, list)):
            return ",".join("-" if item is None else self._dispatch_arg(item) for item in arg)
        return "" if arg is None else _scalar_text(arg)

    def _fallback(self, operator, args):
        # Snapshot copies are deliberately limited to an untracked, out-of-place
        # operation with no observable storage alias in its result.
        if operator != "aten::neg" or len(args) != 1 or not isinstance(args[0], Tensor):
            raise DispatchError(f"{operator} is outside the checkpoint fallback scope")
        if (args[0].device, args[0].dtype) != ("cpu", "float32"):
            raise DispatchError("snapshot fallback requires CPU float32")
        state = self.inspect(args[0])
        if state.requires_grad or not state.is_contiguous:
            raise DispatchError("snapshot fallback requires a contiguous untracked tensor")

        import torch

        source = torch.tensor(state.values, dtype=torch.float32, device="cpu").reshape(state.shape)
        result = torch.ops.aten.neg.default(source)
        return self.tensor(result.flatten().tolist(), result.shape)


def _numbers(text, parse):
    return tuple(map(parse, text.split(","))) if text else ()


def _scalar_text(value):
    return f"{value.real}:{value.imag}" if isinstance(value, complex) else str(value)


def _value_decoder(dtype):
    if dtype.startswith("complex"):
        return lambda value: complex(*map(float, value.split(":")))
    if dtype == "bool":
        return lambda value: value == "1"
    if dtype.startswith(("int", "uint")):
        return int
    return float
