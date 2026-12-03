"""Prepare MNIST checkpoints in PyTorch and compare them with the Rust example."""

import argparse
from array import array
import gzip
import hashlib
from pathlib import Path
import struct
import statistics
import subprocess
import sys
import time
import urllib.request

import torch
from safetensors.torch import load_file, save_file
from torch import nn

MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
ARCHIVES = {
    "train-images-idx3-ubyte": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte": "ec29112dd5afa0611ce80d1b7f02629c",
}
FEATURES = 28 * 28
HIDDEN = 64
CLASSES = 10
BATCH_SIZE = 128
LEARNING_RATE = 0.15


class Classifier(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "cnn":
            self.conv = nn.Conv2d(1, 4, 3, padding=1)
            self.output = nn.Linear(4 * 14 * 14, CLASSES)
        else:
            self.hidden = nn.Linear(FEATURES, HIDDEN)
            self.output = nn.Linear(HIDDEN, CLASSES)

    def forward(self, inputs):
        if self.kind == "cnn":
            features = self.conv(inputs.reshape(-1, 1, 28, 28)).relu()
            features = nn.functional.max_pool2d(features, 2).flatten(1)
        else:
            features = self.hidden(inputs).relu()
        return self.output(features)


def load_model(weights):
    tensors = load_file(weights)
    model = Classifier("cnn" if "conv.weight" in tensors else "mlp")
    model.load_state_dict(tensors)
    return model


def prepare_data(work_dir, archive_dir):
    data_dir = work_dir / "data"
    data_dir.mkdir(exist_ok=True)
    cache = work_dir / "downloads"
    if archive_dir is None:
        cache.mkdir(exist_ok=True)
    for name, digest in ARCHIVES.items():
        filename = name + ".gz"
        source = (archive_dir if archive_dir is not None else cache) / filename
        if source.is_file():
            archive = source.read_bytes()
            if hashlib.md5(archive, usedforsecurity=False).hexdigest() == digest:
                (data_dir / name).write_bytes(gzip.decompress(archive))
                continue
        if archive_dir is not None:
            raise ValueError(f"Missing or invalid MNIST archive {source}")
        with urllib.request.urlopen(MIRROR + filename, timeout=60) as response:
            archive = response.read()
        if hashlib.md5(archive, usedforsecurity=False).hexdigest() != digest:
            raise ValueError(f"MNIST archive checksum mismatch for {name}")
        source.write_bytes(archive)
        (data_dir / name).write_bytes(gzip.decompress(archive))


def dataset_paths(work_dir, split):
    data_dir = work_dir / "data"
    return (data_dir / f"{split}-images-idx3-ubyte", data_dir / f"{split}-labels-idx1-ubyte")


def read_data(work_dir, split):
    images_path, labels_path = dataset_paths(work_dir, split)
    images, labels = bytearray(images_path.read_bytes()), bytearray(labels_path.read_bytes())
    magic, count, rows, columns = struct.unpack_from(">4I", images)
    label_magic, label_count = struct.unpack_from(">2I", labels)
    if (magic, rows, columns) != (2051, 28, 28) or label_magic != 2049:
        raise ValueError("Expected MNIST IDX files with 28x28 images")
    if count != label_count or len(images) != 16 + count * FEATURES or len(labels) != 8 + count:
        raise ValueError("MNIST IDX payload sizes or sample counts do not match")
    return (
        torch.frombuffer(images, dtype=torch.uint8, offset=16).reshape(count, FEATURES),
        torch.frombuffer(labels, dtype=torch.uint8, offset=8).long(),
    )


def train(model, images, labels, epochs):
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    trace = {}
    for epoch in range(epochs):
        running_loss = 0.0
        for first in range(0, len(labels), BATCH_SIZE):
            batch = slice(first, first + BATCH_SIZE)
            inputs = images[batch].float().div_(255)
            targets = labels[batch]
            optimizer.zero_grad()
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()
            if epoch == 0 and first == 0:
                trace = {"logits": logits.detach(), "loss": loss.detach()}
                trace.update({name: parameter.grad.clone() for name, parameter in model.named_parameters()})
            optimizer.step()
            running_loss += loss.item() * len(targets)
        print(f"PyTorch epoch {epoch + 1} mean loss {running_loss / len(labels):.6f}")
    return trace


@torch.inference_mode()
def inference(model, images):
    return torch.cat([model(batch.float().div_(255)) for batch in images.split(BATCH_SIZE)])


def prepare(args):
    args.work_dir.mkdir(parents=True, exist_ok=True)
    prepare_data(args.work_dir, args.archives)
    train_images, train_labels = read_data(args.work_dir, "train")
    model = Classifier(args.model)
    save_file(model.state_dict(), args.work_dir / "initial.safetensors")
    train(model, train_images, train_labels, args.epochs)
    save_file(model.state_dict(), args.work_dir / "pytorch.safetensors")
    test_images, test_labels = read_data(args.work_dir, "t10k")
    accuracy = (inference(model, test_images).argmax(dim=1) == test_labels).double().mean()
    print(f"PyTorch test accuracy {accuracy.item():.4%} on {len(test_labels)} MNIST images")


def compare(label, actual, expected, *, rtol=1e-4, atol=2e-5):
    if actual.keys() != expected.keys():
        raise AssertionError(f"{label} tensor names differ")
    maximum = 0.0
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=rtol, atol=atol, msg=lambda message: f"{label} {name}: {message}")
        maximum = max(maximum, (actual[name] - expected[name]).abs().max().item())
    print(f"{label} max absolute difference {maximum:.3g}")


def verify(args):
    work = args.work_dir
    rust = args.rust_bin.resolve()
    test_inputs, test_labels = read_data(work, "t10k")
    train_inputs, train_labels = read_data(work, "train")
    initial = work / "initial.safetensors"
    trained = work / "pytorch.safetensors"

    model = load_model(trained)
    expected = inference(model, test_inputs)
    logits_path = work / "rust-logits.f32"
    subprocess.run(
        [rust, "evaluate", trained, *dataset_paths(work, "t10k"), str(BATCH_SIZE), logits_path],
        check=True,
    )
    logits = array("f")
    logits.frombytes(logits_path.read_bytes())
    if sys.byteorder != "little":
        logits.byteswap()
    actual = torch.frombuffer(logits, dtype=torch.float32).reshape(-1, CLASSES)
    compare("Inference logits", {"logits": actual}, {"logits": expected})
    if not torch.equal(actual.argmax(dim=1), expected.argmax(dim=1)):
        raise AssertionError("Rust and PyTorch predict different classes")
    print(f"Inference predictions match on all {len(test_labels)} MNIST test images")

    output = work / "rust-parity-trained.safetensors"
    trace_output = work / "rust-trace.safetensors"
    subprocess.run(
        [
            rust, "train", initial, *dataset_paths(work, "train"), output,
            str(args.epochs), str(BATCH_SIZE), str(args.limit), trace_output,
        ],
        check=True,
    )
    model = load_model(initial)
    trace = train(model, train_inputs[:args.limit], train_labels[:args.limit], args.epochs)
    compare("First training batch logits, loss, and gradients", load_file(trace_output), trace)
    cnn = model.kind == "cnn"
    # A small change in convolution rounding can change which pooling location
    # receives a gradient. Keep the first-batch test strict and measure final drift.
    weight_tolerance = 2e-3 if cnn else 2e-5
    compare(
        "Weights after fixed-order SGD", load_file(output), model.state_dict(),
        atol=weight_tolerance,
    )

    rust_model = load_model(output)
    rust_predictions = inference(rust_model, test_inputs).argmax(dim=1)
    torch_predictions = inference(model, test_inputs).argmax(dim=1)
    mismatches = (rust_predictions != torch_predictions).sum().item()
    allowed = len(test_labels) // 1000 if cnn else 0
    if mismatches > allowed:
        raise AssertionError(f"Training produced {mismatches} different predictions, allowed {allowed}")
    rust_accuracy = (rust_predictions == test_labels).double().mean().item()
    torch_accuracy = (torch_predictions == test_labels).double().mean().item()
    print(
        f"Training comparison on {min(args.limit, len(train_labels))} examples per epoch "
        f"for {args.epochs} epochs. Rust {rust_accuracy:.4%}, PyTorch {torch_accuracy:.4%}, "
        f"{mismatches}/{len(test_labels)} different predictions after separate training."
    )


@torch.inference_mode()
def benchmark(args):
    work = args.work_dir
    weights = work / "pytorch.safetensors"
    model = load_model(weights)
    images, _ = read_data(work, "t10k")
    programs = {"RuTorch": args.rust_bin.resolve()}
    if args.baseline:
        programs["RuTorch baseline"] = args.baseline.resolve()

    print(f"CPU forward pass on {len(images)} images (median of {args.repeats} runs)")
    print(f"{'Runtime':<18} {'Batch':>6} {'ms/batch':>12} {'images/s':>12}")
    for size in (1, 32, 128):
        for name, program in programs.items():
            timings = []
            throughput = []
            for _ in range(args.repeats):
                line = subprocess.check_output(
                    [program, "evaluate", weights, *dataset_paths(work, "t10k"), str(size)],
                    text=True,
                )
                timings.append(float(line.split("forward_ms_per_batch=")[1].split()[0]))
                throughput.append(float(line.split("forward_images_per_s=")[1].split()[0]))
            print(f"{name:<18} {size:>6} {statistics.median(timings):>12.4f} {statistics.median(throughput):>12.0f}")

        batches = [batch.float().div_(255) for batch in images.split(size)]
        timings = []
        for _ in range(args.repeats):
            model(batches[0])
            elapsed = 0
            for batch in batches:
                begin = time.perf_counter_ns()
                model(batch)
                elapsed += time.perf_counter_ns() - begin
            timings.append(elapsed / 1e9)
        elapsed = statistics.median(timings)
        print(f"{'PyTorch':<18} {size:>6} {1000 * elapsed / len(batches):>12.4f} {len(images) / elapsed:>12.0f}")


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("prepare")
    check = commands.add_parser("verify")
    timing = commands.add_parser("benchmark")
    for command in (download, check):
        command.add_argument("--work-dir", type=Path, default=Path("mnist-work"))
        command.add_argument("--epochs", type=positive)
    download.add_argument("--archives", type=Path, help="directory containing the four compressed MNIST files")
    download.add_argument("--model", choices=("mlp", "cnn"), default="mlp")
    download.set_defaults(run=prepare, epochs=3)
    check.add_argument("--rust-bin", type=Path, default=Path("target/release/examples/mnist"))
    check.add_argument("--limit", type=positive, default=60000)
    check.set_defaults(run=verify, epochs=3)
    timing.add_argument("--work-dir", type=Path, default=Path("mnist-work"))
    timing.add_argument("--rust-bin", type=Path, default=Path("target/release/examples/mnist"))
    timing.add_argument("--baseline", type=Path, help="path to an older Rust binary for comparison")
    timing.add_argument("--repeats", type=positive, default=5)
    timing.set_defaults(run=benchmark)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    args.run(args)


if __name__ == "__main__":
    main()
