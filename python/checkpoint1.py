"""Python driver for the CPU F32 dispatcher."""

from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class TensorState:
    shape: tuple
    strides: tuple
    offset: int
    version: int
    requires_grad: bool
    is_contiguous: bool
    values: tuple


@dataclass(frozen=True)
class Tensor:
    session: "Session"
    handle: str

    def inspect(self):
        return self.session.inspect(self)

    def backward(self, gradient=None):
        self.session.backward(self, gradient)

    def release(self):
        self.session.release(self)

    def shares_storage(self, other):
        return self.session.shares_storage(self, other)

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
        self._process = subprocess.Popen(
            [str(executable.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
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

    def tensor(self, values, shape, *, requires_grad=False):
        dimensions = ",".join(map(str, shape))
        data = ",".join(map(str, values))
        return Tensor(self, self._success("new", dimensions, data, int(requires_grad)))

    def inspect(self, tensor):
        shape, strides, offset, version, tracked, contiguous, values = (
            self._success("inspect", self._handle(tensor)).split("\t")
        )
        return TensorState(
            _numbers(shape, int), _numbers(strides, int), int(offset), int(version),
            tracked == "1", contiguous == "1", _numbers(values, float),
        )

    def backward(self, tensor, gradient=None):
        fields = [self._handle(tensor)]
        if gradient is not None:
            fields.append(self._handle(gradient))
        self._success("backward", *fields)

    def release(self, tensor):
        self._success("release", self._handle(tensor))

    def shares_storage(self, left, right):
        return self._success("shares_storage", self._handle(left), self._handle(right)) == "1"

    def gradient(self, tensor):
        handle = self._success("grad", self._handle(tensor))
        return Tensor(self, handle) if handle else None

    def call(self, operator, *args, record_grad=True):
        fields = [self._dispatch_arg(arg) for arg in args]
        entry = {"operator": operator, "device": "cpu", "dtype": "float32", "layout": "strided"}
        try:
            status, handle = self._request("dispatch", operator, int(record_grad), *fields)
        except DispatchError:
            self.trace.append({**entry, "implementation": "rust", "status": "error"})
            raise
        if status == "ok":
            self.trace.append({**entry, "implementation": "rust", "status": "passed"})
            for arg in args:
                if isinstance(arg, Tensor) and arg.handle == handle:
                    return arg
            return Tensor(self, handle)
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
            return ",".join(map(str, arg))
        return "" if arg is None else arg

    def _fallback(self, operator, args):
        # Snapshot copies are deliberately limited to an untracked, out-of-place
        # operation with no observable storage alias in its result.
        if operator != "aten::neg" or len(args) != 1 or not isinstance(args[0], Tensor):
            raise DispatchError(f"{operator} is outside the checkpoint fallback scope")
        state = self.inspect(args[0])
        if state.requires_grad or not state.is_contiguous:
            raise DispatchError("snapshot fallback requires a contiguous untracked tensor")

        import torch

        source = torch.tensor(state.values, dtype=torch.float32, device="cpu").reshape(state.shape)
        result = torch.ops.aten.neg.default(source)
        return self.tensor(result.flatten().tolist(), result.shape)


def _numbers(text, parse):
    return tuple(map(parse, text.split(","))) if text else ()
