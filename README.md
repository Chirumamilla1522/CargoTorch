# RuTorch

RuTorch is a native Rust tensor and training crate with reverse-mode automatic differentiation. It supports thirteen CPU dtypes, strided views over shared storage, and a Meta device that tracks tensor metadata without allocating element storage. The crate builds with the Rust standard library.

## PyTorch compatibility

The [PyTorch port plan and checkpoints](docs/pytorch-port-plan.md) track the work toward a drop-in replacement.

The reference is **PyTorch 2.9.0**. Its packaged ATen inventory declares 2,658 native overloads. RuTorch maps 445 of them to partial implementations. The inventory tracks overloads individually, with the supported Rust API, devices, dtypes, and limits for each mapped row.

```sh
python3 -m pip install pyyaml
python3 scripts/operator_coverage.py --csv pytorch-2.9.0-coverage.csv
```

The file inventory walks the pinned commit and its recursive submodule commits in `upstream/pytorch`. It records 115,235 tracked entries, including 78 submodule links. A partial mapping means RuTorch implements some behavior from the upstream file. Files awaiting a rewrite or a decision about their existing format are marked pending.

```sh
python3 scripts/file_inventory.py --csv pytorch-v2.9.0-file-inventory.csv
```

Full compatibility still requires broader dtype and operator coverage, gradient recording through in-place operations, accelerator backends, and PyTorch's Python APIs for models, compilation, and distributed training. The inventory is linked to the [PyTorch 2.9.0 native operator definitions](https://github.com/pytorch/pytorch/blob/v2.9.0/aten/src/ATen/native/native_functions.yaml).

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

Run the CLI with `--help` for batch-size and diagnostic output options. In Rust, use `Checkpoint::from_bytes` and `checkpoint.tensor(name, requires_grad)` to load F32 tensors, or `checkpoint.typed_tensor(name, requires_grad)` to preserve a stored dtype. Use `checkpoint::to_bytes` for F32 tensors and `checkpoint::to_bytes_typed` for mixed-dtype files.

## Supported operations

| PyTorch operation | RuTorch API |
| --- | --- |
| `torch.tensor` | `Tensor::new` and `Tensor::scalar` |
| `torch.promote_types`, `torch.result_type`, `torch.can_cast`, `Tensor.to` | `DType::promote`, `TypedTensor::result_type`, `DType::can_cast`, `TypedTensor::to_dtype` |
| `torch.add`, `torch.sub`, `torch.mul`, `torch.div` | `TypedTensor::add`, `sub`, `mul`, `div` with dtype promotion and trailing-dimension broadcasting |
| `torch.add(..., out=...)` | `TypedTensor::add_scaled_out` with output resizing, category-based casting, and alias checks |
| `torch.matmul`, `torch.vdot` | `CpuTensor::matmul` for supported real and complex tensors and `vdot` for vectors |
| `torch.complex`, `torch.conj`, `torch.conj_physical`, `torch.resolve_conj` | `TypedTensor::complex`, `conj`, `conj_physical`, and `resolve_conj` |
| `torch.real`, `torch.imag`, `torch.view_as_real`, `torch.view_as_complex` | Shared component and reinterpretation views via the corresponding `TypedTensor` methods |
| `torch.transpose`, `torch.permute`, `torch.Tensor.view`, `torch.reshape` | `Tensor::transpose`, `permute`, `view`, `reshape_inferred` |
| `torch.as_strided`, `torch.Tensor.expand`, `torch.select`, `torch.narrow`, basic slicing | `Tensor::as_strided`, `expand`, `select`, `narrow`, `slice` |
| `torch.flatten`, `torch.squeeze`, `torch.unsqueeze`, `torch.diagonal`, `torch.Tensor.unfold` | `Tensor::flatten`, `squeeze`, `squeeze_dim`, `unsqueeze`, `diagonal`, `unfold` |
| `torch.cat`, `torch.stack`, `torch.split`, `torch.chunk`, `torch.unbind` | `Tensor::cat`, `stack`, `split`, `split_with_sizes`, `chunk`, `unbind` |
| `torch.sum`, `torch.mean` | Whole-tensor `sum`, `mean`, or single-axis `sum_dim`, `mean_dim` |
| `torch.exp`, `torch.log`, `torch.sigmoid`, `torch.tanh` | Elementwise `Tensor` methods |
| `torch.softmax`, `torch.log_softmax` | `Tensor::softmax`, `log_softmax` with an axis |
| `Tensor.backward` | `Tensor::backward` and `backward_with` for explicit gradients |
| `torch.no_grad`, `torch.enable_grad`, `Tensor.requires_grad_` | `no_grad` and `enable_grad` closures and `Tensor::requires_grad_` |
| `Tensor.fill_`, `zero_`, `copy_`, `add_`, `sub_`, `mul_`, `div_`, `relu_` | In-place `Tensor` methods for untracked operands and use within `no_grad` |
| `torch.clone`, `Tensor.detach` | `Tensor::clone_tensor` for an independent copy and `detach` for a storage-sharing alias |
| `torch.nn.Linear`, `torch.relu` | `nn::Linear` and `Tensor::relu` |
| `torch.nn.functional.conv2d`, `max_pool2d` | `nn::Conv2d` and `Tensor::conv2d`, `max_pool2d` for CHW or NCHW |
| `torch.nn.functional.layer_norm`, `gelu`, `embedding` | `Tensor::layer_norm`, `gelu_tanh`, and dense `embedding` and `embedding_indices` |
| `torch.gather`, `torch.Tensor.masked_fill` | `Tensor::gather` with `IndexTensor` and `masked_fill` with a `BoolTensor` and scalar value |
| `torch.nn.functional.cross_entropy` | `Tensor::cross_entropy` with class indices and mean reduction |
| `torch.optim.SGD` | `optim::Sgd` with a fixed learning rate |

Views expose their element strides and storage offset. `view` requires a shape compatible with those strides. `reshape` and `reshape_inferred` copy when the new shape requires it. `data()` returns a `TensorData<T>` snapshot that dereferences to an element slice in logical row-major order. Use `&tensor.data()` where a borrowed slice is expected. A later call sees writes through storage-sharing aliases.

`TypedTensor` exposes slicing, narrowing, selection, diagonal views, sliding windows, and axis movement on CPU and Meta. `tensor_split` returns a fixed number of balanced pieces, and `tensor_split_at` uses slice endpoints. Use `tensor_split_by` for a scalar count or a vector of endpoints stored in a CPU I64 tensor. `cat` and `stack` promote input dtypes and preserve channels-last stride order when PyTorch would select that format.

Split and unbind outputs share storage and version counters. PyTorch also applies special autograd checks when a base tensor is mutated and its split outputs are reused. Those checks are pending.

Backward accumulates gradients on trainable leaf tensors. Call `zero_grad` on those tensors before each training step. RuTorch retains the graph for repeated backward passes while the output is alive. An SGD step updates parameter storage in place and preserves the gradient slot. Rust's `Tensor::clone()` shares the tensor handle, so existing aliases see the update. Backward reports `Error::ModifiedInPlace` when saved tensor versions have changed.

The default `Tensor` is `CpuTensor<f32>`. Use `CpuTensor<f64>`, `CpuTensor<Float16>`, or `CpuTensor<BFloat16>` to select a floating type statically, and `TypedTensor` for runtime dtype selection and mixed-dtype arithmetic. First-order autograd supports F16, BF16, F32, F64, and casts among them. CPU matrix multiplication, convolution, sum, and mean use F32 accumulators for F16 and BF16 inputs. SafeTensors preserves the raw bits of both 16-bit formats.

Dense storage also supports BOOL, U8, I8, I16, I32, and I64. Float-to-integer conversion uses Rust's saturating float-to-I64 conversion before narrowing, so out-of-range results can differ from PyTorch.

Complex tensors use half, single, or double precision components through `ComplexFloat16`, `Complex32`, and `Complex64`. The dtype names are C32, C64, and C128. C32 covers basic arithmetic and component views. C64 and C128 also support division, matrix multiplication, and complex exponential and logarithm with first-order autograd. Use `backward_with` to seed a complex output, or reduce a real scalar loss. Real and imaginary projections share storage and version counters with the complex tensor. SafeTensors supports C64 checkpoints in addition to the real dtypes.

### Devices

`TypedTensor` factories take an explicit `Device::Cpu` or `Device::Meta`. CPU `empty` and `empty_strided` initialize storage to zero. Meta supports metadata for the typed views, conjugation and complex views, add, sub, mul, div, matmul, and sum. For example, an F32 shape probe for a batched matrix product can run without allocating either operand or its result.

```rust
use rutorch::{DType, Device, TypedTensor};

let left = TypedTensor::empty(&[8, 64, 128], DType::F32, Device::Meta, false)?;
let right = TypedTensor::empty(&[128, 256], DType::F32, Device::Meta, false)?;
assert_eq!(left.matmul(&right)?.shape(), &[8, 64, 256]);
# Ok::<(), rutorch::Error>(())
```

`to_device` converts an existing CPU tensor to Meta. Backward on a Meta graph produces gradient metadata for its Meta leaves and checks the versions of saved tensors. Copying a Meta tensor back to CPU, saving it to SafeTensors, or propagating its gradient to a CPU leaf requires values and returns `Error::NoData`. The supported elementwise operators also accept a rank-zero CPU operand with a Meta tensor. CUDA and MPS device names can be represented, and allocating tensors on them requires future backends.

### Reductions

`TypedTensor` supports multi-axis sum, mean, extrema, logical reductions, nonzero counts, log-sum-exp, and corrected variance and standard deviation. It also supports products and indexed extrema along one axis. Arithmetic reductions accept explicit output dtypes where PyTorch exposes that option. CPU NaN-skipping reductions support real floating-point inputs, and `nansum` also accepts integral inputs. Variance and standard deviation use the real component dtype for complex inputs. CPU C32 moments support forward computation, and their backward passes report the unsupported complex-half kernels.

`amin` and `amax` divide gradients among tied extrema. `min_dim` and `max_dim` return I64 indices and send the gradient to the first selected element. `aminmax` returns both extrema together and reports an error if used in backward, matching PyTorch.

### Scans and order statistics

`cumsum`, `cumprod`, `logcumsumexp`, `cummin`, and `cummax` run along a chosen axis. CPU sums and products use PyTorch's widened accumulators for the supported dtypes. Cumulative extrema return I64 indices and select the last matching position. CPU `cumprod` reports an error in backward when zeros require mixing incompatible input and output dtypes.

`sort` and `argsort` support stable ordering and preserve dense stride order. `topk`, `kthvalue`, `median_dim`, and `nanmedian_dim` return selected values and I64 indices. Backward scatters gradients to the saved indices. Unstable sort and top-k can choose different equal-valued indices from PyTorch.

`quantile` and `nanquantile` accept scalar or vector probabilities in the same F32 or F64 dtype as the input. Choose linear, lower, higher, nearest, or midpoint interpolation with `QuantileInterpolation`. Linear interpolation propagates gradients to the probabilities as well as the input values. Distinct unstable sort orders can assign gradients to different positions when values tie.

### Indexed reads and writes

`TypedTensor` supports `gather`, `take`, `take_along_dim`, `index_select`, `scatter`, `scatter_add`, `scatter_value`, `index_add`, `index_copy`, and `index_fill`. Index tensors use I32 or I64 as required by the operation. Repeated indices accumulate in gather backward and in scatter-add forward. CPU replacement writes use the last source value in logical row-major order when indices repeat. Scatter backward requires matching source and index shapes when the source requires a gradient.

Meta can infer output shape for the supported indexed operations. A CPU operation that needs index values returns `Error::NoData` when the index tensor resides on Meta.

`TypedTensor::index` and `index_put` take a list of optional tensors. Each `None` retains an input axis. I32 and I64 indices broadcast together, and a multidimensional boolean mask consumes one input axis per mask dimension. Separated tensor indices place their broadcast dimensions first in the result. `index_put` supports both replacement and accumulation. `put` uses flattened logical I64 offsets. Negative integer offsets wrap from the end of the indexed axis or flat tensor.

CPU indexing accumulates gradients at repeated positions. Use accumulation when the assignment itself must combine repeated indices. RuTorch visits repeated replacements in logical row-major order. In-place `index_put_` and `put_` support mutation with autograd recording off. Meta can infer advanced read shapes using integer index metadata and concrete CPU masks.

`scatter_reduce` combines individual values with `IndexedReduction::Sum`, `Product`, `Mean`, `Min`, or `Max`. `index_reduce` reduces whole slices and supports product, mean, minimum, and maximum. Both accept `include_self` and leave untouched destinations unchanged. Real first-order gradients handle repeated destinations, products containing zeros, and tied extrema. In-place reductions require autograd recording off, and the deprecated scalar and tensor scatter reduction overloads support forward computation.

### Masks and nonzero coordinates

`TypedTensor::where_tensor` selects between two broadcastable tensors and promotes their dtypes. The scalar overloads apply PyTorch's wrapped-scalar promotion. `masked_fill` replaces values with a scalar, and `masked_fill_tensor` takes a rank-zero tensor that can receive gradients. `masked_scatter` copies source values to true positions in row-major order. The in-place variants support tracked tensors inside `no_grad`.

`masked_select` returns a flat vector of selected values. `nonzero` and `argwhere` return an I64 coordinate matrix, and `where_indices` and `nonzero_numpy` return a vector for each axis. These data-dependent operations require CPU values. `nonzero_static` fixes the number of output rows, padding or truncating on CPU and inferring the output shape on Meta.

### Comparisons and bitwise operations

`TypedTensor` compares broadcastable tensors with `eq`, `ne`, `lt`, `le`, `gt`, and `ge`. Use the `_scalar` forms for wrapped scalars. Logical operations, `isclose`, and classifications such as `isfinite` return boolean tensors. On CPU, bitwise operations work on integers and booleans, and shifts work on integers. In-place variants write values in the destination dtype and require autograd recording off for tracked tensors.

`equal` and `allclose` return a Rust `bool`. `item` and `is_nonzero` read one CPU element, and `is_same_size` compares shapes on CPU or Meta. Elementwise comparison, classification, and bitwise operators can infer output metadata on Meta.

### Elementwise arithmetic

`div_mode` and `div_scalar_mode` take `DivisionRounding::True`, `Trunc`, or `Floor`. True division promotes integral inputs to F32. Rounded division retains the promoted integral dtype and returns zero gradients for differentiable inputs. The separate `floor_divide` operation supports forward computation. `remainder` follows the divisor's sign, and `fmod` follows the dividend's sign.

CPU F16 and BF16 truncating division follows PyTorch's scalar kernel. PyTorch's vectorized kernel can round the quotient across an integer boundary before truncation.

`minimum` and `maximum` propagate NaNs and split gradients at ties. `fmin` and `fmax` prefer the non-NaN operand and route tied gradients to the left operand. `copysign` copies sign bits, including signed zeros. `neg` negates values, and `positive` returns a tensor alias. In-place arithmetic preserves the destination shape and dtype and supports tracked tensors inside `no_grad`.

`pow` broadcasts tensor bases and exponents. Use `pow_scalar` for a scalar exponent and `pow_from` for a scalar base. CPU integral power wraps on overflow and accepts negative integral tensor exponents. On CPU, `pow_scalar` rejects negative integral exponents with integral or boolean bases. `float_power` and its scalar variants use F64 or C128. The in-place variants require that exact destination dtype.

`square`, `sqrt`, `rsqrt`, and `reciprocal` preserve the dense stride order. Roots and reciprocal promote integral and boolean inputs to F32. CPU supports first-order gradients for real floating types, C64, and C128, and Meta tracks output and gradient metadata. Reduced-precision CPU reciprocal square root follows the scalar kernel and rounds the intermediate square root to the input dtype. PyTorch's AVX2 and AVX-512 kernels keep that intermediate in F32, which can change the result.

`TypedTensor` supports `exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `sigmoid`, and normalized `sinc`. These strided operations support first-order CPU gradients for real floating types, C64, and C128. Meta also accepts C32. Integral and boolean inputs promote to F32 for out-of-place calls. `deg2rad` and `rad2deg` accept real inputs on both devices. Use `no_grad` to apply their in-place variants to tracked tensors.

### Matrix products and contractions

`matmul` broadcasts batch dimensions. `mm`, `mv`, `bmm`, and `dot` check the operation's operand ranks. `vdot` conjugates its first vector, `outer` uses elementwise promotion, and `inner` contracts the last dimension. `tensordot` contracts explicit pairs of axes, including size-one axes that broadcast. CPU matrix products support matching integral, real floating, C64, and C128 dtypes. Integral accumulation wraps to the result dtype. Use `int_mm` for an I8 product with an I32 result, and `int_mm_out` for a preallocated contiguous I32 destination of the result shape.

`addmm`, `addmv`, `addbmm`, `baddbmm`, and `addr` take a broadcastable bias tensor and scalar `beta` and `alpha` coefficients. A zero beta discards the bias values. In-place calls require the destination shape to match the result and support tracked operands inside `no_grad`. CPU matrix products compute through Rust kernels, so floating-point rounding and behavior with overlapping operands can differ from accelerated PyTorch kernels.

## Verify

```sh
cargo test --all-targets
python3 tests/pytorch_parity.py
python3 tests/operator_fixtures.py
```

The XOR test compares the first forward and backward passes and the result after 400 SGD steps. The operator fixture test generates 47 PyTorch reference cases for forward values and gradients, 146 CPU and Meta view and join outputs, 136 reduction outputs, 110 ordering and scan outputs, 84 indexed and quantile outputs, 61 masking and nonzero outputs, 61 advanced indexing outputs, 170 scatter and index reduction outputs, 243 comparison, classification, and bitwise outputs, 224 elementwise arithmetic outputs, 210 power and root outputs, 824 transcendental outputs, 887 matrix product outputs, and 32 other Meta cases. It also checks in-place writes, 14 saved-version cases, promotion and casting rules across all thirteen dtypes, complex and mixed-dtype autograd, reduced-precision and F64 training, and SafeTensors interoperability.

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
