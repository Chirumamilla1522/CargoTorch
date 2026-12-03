# RuTorch

RuTorch is a native Rust CPU tensor and training crate with reverse-mode automatic differentiation. It uses contiguous, row-major tensors and builds with the Rust standard library.

## PyTorch compatibility

The reference is **PyTorch 2.9.0**. Its packaged ATen inventory declares 2,658 native overloads. RuTorch maps 29 of them to partial implementations for CPU F32 values. The inventory tracks overloads individually, with the supported Rust API and limits for each mapped row.

```sh
python3 -m pip install pyyaml
python3 scripts/operator_coverage.py --csv pytorch-2.9.0-coverage.csv
```

The file inventory walks the pinned commit and its recursive submodule commits in `upstream/pytorch`. It records 115,235 tracked entries, including 78 submodule links. A partial mapping means RuTorch implements some behavior from the upstream file. Files awaiting a rewrite or a decision about their existing format are marked pending.

```sh
python3 scripts/file_inventory.py --csv pytorch-v2.9.0-file-inventory.csv
```

Full compatibility also requires more dtypes and operators, strided views and in-place semantics, device dispatch, GPU kernels, and the PyTorch Python APIs for models, compilation, and distributed training. The inventory is linked to the [PyTorch 2.9.0 native operator definitions](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/native_functions.yaml).

## Run the XOR example

```sh
cargo run --example train
```

The example trains a two-layer ReLU network on XOR. Both layers use explicit initial parameters so the run can be reproduced and compared against PyTorch.

## Run MNIST from a PyTorch checkpoint

Install the Python packages used to train and export the reference model, then build the Rust example.

```sh
python3 -m pip install torch==2.9.0 safetensors==0.7.0
python3 scripts/mnist.py prepare
cargo build --release --locked --example mnist
```

The preparation script downloads and verifies the four MNIST archives, then trains a deterministic `784 → 64 → 10` ReLU classifier. Pass `--archives PATH` to unpack a local copy of the four `.gz` files. Data and generated checkpoints go in `mnist-work/`.

Run Rust inference to print one class per image.

```sh
target/release/examples/mnist predict \
  mnist-work/pytorch.safetensors mnist-work/data/t10k-images-idx3-ubyte 8
```

The checkpoint must contain F32 tensors named `hidden.weight`, `hidden.bias`, `output.weight`, and `output.bias`. The CLI validates their shapes and accepts uncompressed 28×28 MNIST IDX images. It flattens each image in row-major order and divides pixel values by 255.

Train with Rust and evaluate the saved checkpoint.

```sh
target/release/examples/mnist train \
  mnist-work/initial.safetensors \
  mnist-work/data/train-images-idx3-ubyte \
  mnist-work/data/train-labels-idx1-ubyte \
  mnist-work/rust-trained.safetensors 3

target/release/examples/mnist evaluate \
  mnist-work/rust-trained.safetensors \
  mnist-work/data/t10k-images-idx3-ubyte \
  mnist-work/data/t10k-labels-idx1-ubyte
```

The same CLI recognizes the CNN exported below by its `conv.weight` tensor. Its layers are `Conv2d`, ReLU, max pooling, and a linear classification head.

```sh
python3 scripts/mnist.py prepare --model cnn --work-dir mnist-cnn-work
python3 scripts/mnist.py verify --work-dir mnist-cnn-work
```

Run the CLI with `--help` for batch-size and diagnostic output options. In a Rust program, call `Checkpoint::from_bytes` and `checkpoint.tensor(name, requires_grad)` to load named tensors. `checkpoint::to_bytes` serializes tensors so PyTorch can read them through the Python SafeTensors library.

## Supported operations

| PyTorch operation | RuTorch API |
| --- | --- |
| `torch.tensor` | `Tensor::new` and `Tensor::scalar` |
| `torch.add`, `torch.sub`, `torch.mul`, `torch.div` | `Tensor::add`, `sub`, `mul`, `div` with trailing-dimension broadcasting |
| `torch.matmul` | `Tensor::matmul` for vectors, matrices, and broadcast batches |
| `torch.transpose`, `torch.permute`, `torch.reshape` | `Tensor::transpose`, `permute`, `reshape` with contiguous outputs |
| `torch.sum`, `torch.mean` | Whole-tensor `sum`, `mean`, or single-axis `sum_dim`, `mean_dim` |
| `torch.exp`, `torch.log`, `torch.sigmoid`, `torch.tanh` | Elementwise `Tensor` methods |
| `torch.softmax`, `torch.log_softmax` | `Tensor::softmax`, `log_softmax` with an axis |
| `Tensor.backward` | `Tensor::backward` and `backward_with` for explicit gradients |
| `torch.nn.Linear`, `torch.relu` | `nn::Linear` and `Tensor::relu` |
| `torch.nn.functional.conv2d`, `max_pool2d` | `nn::Conv2d` and `Tensor::conv2d`, `max_pool2d` for CHW or NCHW |
| `torch.nn.functional.layer_norm`, `gelu`, `embedding` | `Tensor::layer_norm`, `gelu_tanh`, and dense `embedding` |
| `torch.nn.functional.layer_norm`, `gelu`, `embedding` | `Tensor::layer_norm`, `gelu_tanh`, and dense `embedding_indices` |
| `torch.gather`, `torch.Tensor.masked_fill` | `Tensor::gather` with `IndexTensor` and `masked_fill` with a `BoolTensor` and scalar value |
| `torch.nn.functional.cross_entropy` | `Tensor::cross_entropy` with class indices and mean reduction |
| `torch.optim.SGD` | `optim::Sgd` with a fixed learning rate |

Backward accumulates gradients on trainable leaf tensors. Call `zero_grad` on those tensors before each training step. RuTorch retains the graph for repeated backward passes while the output is alive. An SGD step replaces the current parameter handle with an updated leaf. Clones taken before the step still refer to the prior parameter values and gradient slots.

The current scope is single-threaded CPU arithmetic in `f32` with first-order gradients. `IndexTensor` and `BoolTensor` contain shaped `i64` indices and `bool` masks. `Checkpoint::index_tensor`, `Checkpoint::bool_tensor`, and `checkpoint::to_bytes_typed` handle mixed F32, I64, and BOOL SafeTensors checkpoints.

## Verify

```sh
cargo test --all-targets
python3 tests/pytorch_parity.py
python3 tests/operator_fixtures.py
```

The XOR test compares the first forward and backward passes and the result after 400 SGD steps. The operator fixture test generates 31 PyTorch reference cases for forward values and gradients. It also checks mixed-dtype SafeTensors interoperability in both directions.

```sh
cargo build --release --locked --example mnist
python3 scripts/mnist.py verify
```

The MNIST check compares both implementations using the same PyTorch checkpoint on all 10,000 test images. It then checks first-batch gradients and compares independently trained models after three fixed-order epochs over all 60,000 training images. The CNN check allows up to 0.1% prediction disagreement after separate training and uses a final parameter absolute tolerance of `2e-3` plus the relative tolerance of `1e-4`. It keeps strict tolerances for same-checkpoint inference and first-batch gradients.

## Apple M3 benchmark

The script compares single-threaded MLP forward passes using the same checkpoint and test data. It warms up each runtime, excludes preprocessing, and reports the median of five runs. Pass `--baseline PATH` to compare with an earlier RuTorch binary.

```sh
python3 scripts/mnist.py benchmark
```

| Batch size | RuTorch 0.2 ms/batch | RuTorch 0.3 ms/batch | PyTorch 2.9 ms/batch |
| ---: | ---: | ---: | ---: |
| 1 | 0.057 | 0.050 | 0.0082 |
| 32 | 0.311 | 0.126 | 0.0148 |
| 128 | 1.087 | 0.337 | 0.0300 |

MNIST archives are available from the [CVDF mirror](https://github.com/cvdfoundation/mnist). The checkpoint layout follows the [SafeTensors format](https://github.com/huggingface/safetensors#format).
