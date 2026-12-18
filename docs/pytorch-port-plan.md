# PyTorch 2.9.0 Rust port plan

The target is a drop-in replacement for the agreed PyTorch 2.9.0 release surface. Existing Python programs should run through the Rust runtime, including training and accelerator workloads. LibTorch can bridge gaps during development. Completion requires running the release checks with that fallback disabled. This plan assumes thin language and extension bindings and calls to vendor libraries are allowed. Confirm that boundary and the platform matrix at checkpoint 0.

## Starting point

| Item | Baseline |
| --- | --- |
| CargoTorch commit | [`da31c54`](https://github.com/Chirumamilla1522/CargoTorch/commit/da31c545e63ed6ceb446a9cc4d3fe8e0b32ae4ec) |
| Upstream reference | PyTorch `v2.9.0`, commit `0fabc3ba44823f257e70ce397d989c8de5e362c1` |
| Packaged ATen inventory | 433 of 2,658 overloads partially mapped. This is a mapping count, with no full-parity claim. |
| Upstream file inventory | 65 partial mappings across 115,235 tracked entries, including 78 submodule links |
| Runtime | CPU and Meta tensor APIs, strided views, first-order autograd, and SafeTensors support |
| Existing CI | Rust formatting, lint, and tests on Linux and macOS. PyTorch parity runs separately from CI. |

## Checkpoint 0 — Reproduce the baseline and define release scope

- [x] Pin the Rust baseline commit and reference PyTorch revision. Keep the upstream checkout and generated datasets outside the published tree.
- [x] Reproduce formatting, lint, Rust tests, operator parity, and XOR training parity from a clean snapshot of the published commit on macOS arm64 with Rust 1.96.0. See the commands below.
- [x] Run the source inventory against the initialized upstream checkout and record the result.
- [x] Add a CPU parity CI job with pinned Python dependencies. Publish the operator inventory and parity summary as job artifacts.
- [ ] Record the release matrix by OS, architecture, Python version, device, dtype, layout, and subsystem. Track unavailable hardware and unverified combinations explicitly.
- [ ] Decide which compatibility surfaces ship together. Include the Python API, serialization formats, compiler and export features, distributed backends, and extension interfaces. Record the permitted role of language bindings and vendor libraries.

**Exit check.** A fresh checkout can run the pinned baseline in CI. The release matrix declares what must pass and where each combination will be tested.

## Checkpoint 1 — Route real calls through a generated dispatcher

Keep the existing Rust kernels behind a single dispatch path before adding more handwritten operator families.

| Task | Change | Check |
| --- | --- | --- |
| 1.1 | Extend `scripts/operator_coverage.py` or reuse its parser to emit a deterministic schema manifest from the pinned ATen definitions. Include overload IDs, defaults, aliasing, and mutation metadata. | Regenerate twice and compare the output. Every schema in the current packaged inventory has a unique entry, including those awaiting an implementation. |
| 1.2 | Generate Rust registration and dispatch code for a first slice. Route `add.Tensor`, `transpose.int`, `copy_`, `sum`, and `matmul` to the existing Rust APIs. | Each call passes through the generated registry. Unknown and unsupported cases return a defined error in Rust-only mode. |
| 1.3 | Add a Python compatibility entry point for the slice, with isolated tests against upstream PyTorch. Establish the tensor handle and ownership contract before expanding the bindings. | Python can create tensors, execute the slice, and run backward. A transposed view observes a write through the base. A mutation of a saved tensor produces the expected backward error. |
| 1.4 | Add explicit runtime modes for Rust-only execution and execution with LibTorch fallback. Record the overload, device, dtype, layout, and selected implementation for each dispatch. | A known missing operation records a fallback in mixed mode and fails in Rust-only mode. Supported tests assert zero fallback calls, including calls made by decompositions. |
| 1.5 | Run a differential harness that compares values, dtype, shape, strides, storage offset, aliasing, versions, errors, and gradients where applicable. | CI publishes per-case results for the slice. A deliberately perturbed result fails the check, and a forced fallback cannot turn a Rust-only failure green. |

**Exit check.** One Python integration test runs a forward and backward pass through Rust and demonstrates shared-storage writes. The same CI run proves that fallback is observable in mixed mode and rejected in Rust-only mode.

### Checkpoint 1 evidence

- [x] Generated a deterministic manifest for all 2,658 ATen overloads and verified that the generated Rust lookup matches the checked-in file.
- [x] Ran the five registered operators from Python in CPU F32. The integration tests check values, shapes, strides, offsets, tensor versions, and first-order gradients. Leaf gradients use RuTorch's snapshot API.
- [x] Checked that writing through a transposed view updates its base. Mutating a saved tensor causes the expected backward error.
- [x] Observed a LibTorch fallback for out-of-place `aten::neg` in mixed mode and verified that Rust-only mode rejects it. The prototype permits fallback only for a contiguous, untracked CPU F32 snapshot, so it cannot transfer views or autograd graphs to LibTorch.
- [x] Verified that a wrong value fails parity and that a fallback trace fails the Rust-only workload check.
- [x] Verified the checkpoint on GitHub Actions. The parity job and both Rust jobs passed. [CI run #4](https://github.com/Chirumamilla1522/CargoTorch/actions/runs/49448930066)

The Python driver owns tensors in a Rust subprocess and exchanges handles and metadata with it. It exercises the dispatcher as a prototype for the compatibility entry point. Mixed mode copies data only for the explicitly supported fallback case.

Run the checkpoint locally with the reference environment below.

```sh
cargo build --locked --offline --example checkpoint1
mkdir -p target/checkpoint1
python3 scripts/operator_coverage.py --manifest target/checkpoint1/schemas.json
python3 tests/checkpoint1_parity.py --report target/checkpoint1/parity.json
```

## Checkpoint 2 — Make the shared tensor rules reliable

- [x] Match storage ownership, shared versions, view lifetimes, strides, offsets, and contiguity for the checkpoint slice. Record the fallback storage boundary.
- [x] Verify resizing, casting, and overlap errors for the slice's `out=` operations.
- [x] Verify dtype promotion, wrapped scalars, CPU and Meta selection, broadcasting, and empty tensors for the slice.
- [x] Verify tracked writes, saved tensor errors and release, repeated and higher-order backward, and concurrent Python calls for the slice.
- [x] Verify transposed and expanded inputs, chained views, complex conjugation, integer overflow, and NaN behavior for the slice.

**Exit check.** Run the pinned upstream acceptance cases for the Checkpoint 1 slice and its functional, in-place, and `out=` variants through the Rust Python entry point with fallback disabled. Run the checkpoint comparisons for mutation, error paths, and numerical output.

### Checkpoint 2 parity coverage

GitHub Actions compares CPU and Meta cases against PyTorch 2.9.0 with fallback disabled. The `checkpoint2` artifact contains the differential report and a separate upstream report with each test name, parameters, source revision and Rust dispatch counts.

The checkpoint suites and XOR training parity run on Ubuntu. The full operator fixture suite uses the macOS arm64 baseline. A Linux run exposed a complex `log2` difference between the PyTorch wheel's scalar and vector paths, which remains open for the CPU operator checkpoint.

- Slice, expand, and contiguous conversion check strides, offsets, shared storage and versions, and whether a view survives release of its base handle.
- `add.out` checks writes to strided destinations, output casting and resizing, and storage growth that preserves live views. The suite also checks resized outputs for axis sum, whole-tensor sum, and matrix multiplication.
- `copy_`, `add_.Tensor`, and `add.out` check rejection of expanded destinations and partially overlapping dense aliases. The tests compare destination values and versions after rejection. They also cover exact and disjoint aliases.
- Tensor and wrapped scalar promotion, signed integer overflow, empty broadcasting, NaN propagation, complex conjugate views, and CPU scalar dispatch to Meta use the native Rust kernels.
- Tracked writes through views check gradient history before and after mutation, including casting in `copy_` and transposed sibling views. `transpose_` also checks recorded metadata changes on a non-leaf tensor.
- Autograd tests cover saved tensor release, retained graphs, seeded backward, CPU second derivatives through matrix multiplication, chained views and tracked view writes, and second-derivative metadata on Meta. Concurrent Python calls share an ordered connection to the Rust tensor owner.

Mixed mode still materializes a contiguous, untracked CPU F32 snapshot for the supported fallback. The fallback returns independent storage, including when the input is a contiguous view with a nonzero offset. Checkpoint 1 regression tests cover that boundary.

Tracked `transpose_` under no-grad preserves existing gradient snapshots and validates older graph shapes on CPU and Meta. The tests cover fresh leaves, leaves already referenced by a graph, and leaves with accumulated gradients.

The upstream runner executes 30 CPU and Meta cases from six source files at the pinned PyTorch commit. It uses the original test bodies and PyTorch's comparison assertions. The harness supplies the device and dtype arguments and creates Rust-backed inputs through `python/rutorch.py`. The accepted case list lives in `tests/checkpoint2_upstream.py`. Broader Python API and upstream suite coverage remain part of the release plan.

Run the checkpoint comparisons and upstream cases locally after building the dispatcher as above. Install `expecttest==0.3.0` for the upstream assertion harness. The upstream runner can read the pinned local checkout or use `--download` to fetch and verify the same sources.

```sh
mkdir -p target/checkpoint2
python3 tests/checkpoint2_parity.py --report target/checkpoint2/parity.json
python3 tests/checkpoint2_upstream.py --report target/checkpoint2/upstream.json
```

## Checkpoint 3 — Complete CPU and Meta dispatch coverage

| Order | Batch | Demonstration |
| --- | --- | --- |
| 1 | Factories and conversion, pointwise math, comparison, and reductions | Run dtype, broadcasting, scalar, empty-tensor, and Meta shape cases from the same registry. |
| 2 | Indexing, masks, scatter and gather, ordering, and shape operators | Exercise repeated indices, overlapping views, and deterministic behavior where PyTorch guarantees it. |
| 3 | Linear algebra, convolution, normalization, losses, and optimizers | Pass forward and backward operator cases and train a small model through the Python API. |
| 4 | Remaining CPU and Meta contracts, including sparse, quantized, and special layouts in the release matrix | Account for every applicable schema and kernel registration, including unsupported combinations that PyTorch rejects. |

- [ ] Generate common wrappers from schemas and backward code from upstream derivative definitions where practical.
- [ ] Reuse decompositions when eager aliasing, mutations, dtype behavior, and gradients match. Add focused tests when the decomposition changes execution order or precision.
- [ ] Test each batch with fallback disabled. Run the broader regression suite at the checkpoint and when shared runtime behavior changes.

**Exit check.** Every CPU and Meta combination in the release matrix has a verified result or a verified matching rejection. Existing XOR and MNIST results remain regression checks alongside upstream tests.

### Batch 1 CPU and Meta evidence

Batch 1 adds 59 ATen overloads to the generated dispatcher, bringing it to 88. The Rust-only suite requires a successful dispatch for every new overload and compares the results with PyTorch 2.9.0.

- Factories and conversion cover default allocation, explicit strides, like factories, dtype conversion, copy and alias behavior, and CPU-to-Meta transfers. CPU `empty` checks metadata because the reference leaves its values unspecified.
- Pointwise tests cover arithmetic promotion, scalar and tensor comparisons, broadcasted operations, NaN and infinity classification, and a first-order backward pass.
- Reduction tests cover dimension and dtype overrides, empty inputs, and output shapes on Meta. The batch covers the registered strided overloads and tested combinations in `tests/checkpoint3_batch1.py`.

GitHub Actions publishes the case results and dispatch traces as `checkpoint3-batch1`. To run it locally, build the dispatcher as above, create the report directory, and run the batch suite.

```sh
mkdir -p target/checkpoint3/batch1
python3 tests/checkpoint3_batch1.py --report target/checkpoint3/batch1/parity.json
```

### Batch 2 CPU and Meta evidence

Batch 2 adds 61 ATen overloads to the generated dispatcher, bringing it to 149. The suite requires a successful Rust-only dispatch for every new overload.

- Indexing and indexed writes cover broadcasted integer indices, boolean masks on CPU, repeated indices with accumulation, and bounds errors. Gather and flattened selection compare gradients for repeated indices.
- Masking and scatter cover scalar and tensor branches, masked fills and copies, and indexed reductions with and without the destination value. Meta cases validate output metadata and reject data-dependent shapes such as `nonzero`. Fixed-size `nonzero_static` runs on both devices.
- Ordering covers stable tie order, value and index pairs, selection, medians, and cumulative operations. Selected stable cases require the same index order as PyTorch.
- Shape tests cover shared storage and versions, overlapping view reads and their gradients, rejected overlapping writes, explicit flattening copies, and empty lists from operations such as `unbind`.

The checkpoint exercises the registered overloads on the tested CPU and Meta combinations. In-place indexed and mask writes in this batch cover untracked calls and writes with recording disabled where the kernel supports them. GitHub Actions publishes the results and dispatcher traces as `checkpoint3-batch2`.

```sh
mkdir -p target/checkpoint3/batch2
python3 tests/checkpoint3_batch2.py --report target/checkpoint3/batch2/parity.json
```

## Checkpoint 4 — Bring up accelerator backends

- [ ] Establish allocation, transfers, stream and event ordering, synchronization, and device error handling for each accelerator in the release matrix.
- [ ] Run the checkpoint 1 slice on the first accelerator before porting more kernels. Include a cross-stream dependency and a device transfer with autograd.
- [ ] Reuse tested dispatch paths and vendor libraries where the release contract permits them. Run per-device operator and gradient tests on actual hardware.
- [ ] Run mixed-precision inference and training. Compare correctness, throughput, and peak memory to the reference on the same host.

**Exit check.** Each accelerator marked supported passes its required operator and workload jobs with fallback disabled. Each job records the hardware, driver, and reference build.

## Checkpoint 5 — Verify the application and ecosystem surfaces

- [ ] Run unchanged reference Python examples for `torch.nn`, optimizers, random generators, and data loading. Verify seeds and state restoration for the supported configurations.
- [ ] Load upstream checkpoints and reload checkpoints written by CargoTorch in upstream PyTorch. Include tensor aliasing and model plus optimizer state.
- [ ] Verify compilation and export, symbolic shapes and graph breaks, distributed collectives and training, and the extension and custom operator interfaces.
- [ ] Build and install release packages on each supported platform. Run tests in clean environments using the installed package.

**Exit check.** The release matrix links to a passing upstream comparison or a recorded matching rejection for every supported application and ecosystem surface.

## Checkpoint 6 — Retire fallback and audit the release

- [ ] Remove LibTorch fallback from the runtime build. Inspect the package dependencies and run in an environment without an upstream PyTorch installation to catch hidden runtime calls.
- [ ] Re-run all applicable upstream suites and workload checks against the packaged build. Track numerical tolerances, performance, and memory against the same reference and hardware.
- [ ] Resolve unverified release rows. Record reference failures only when they reproduce in the pinned upstream build under the same conditions.
- [ ] Publish the release evidence by subsystem, platform, and device, including test logs and benchmark results.

**Exit check.** All required release checks pass against the installed package. The runtime routes zero calls through LibTorch.

## Progress reporting

Track each result by overload, platform, device, dtype, layout, and relevant behavior. A single passing example proves only that case. Use the following measures for checkpoint updates.

| Measure | Evidence |
| --- | --- |
| Rust-only parity | Passing cases and total applicable cases, grouped by subsystem and backend |
| Fallback | Distinct overloads and total calls for named test runs and workloads |
| Remaining gaps | Missing implementation, parity failure, or unverified environment, with a reproducer or explicit dependency |
| Regression status | Test or benchmark run, reference version, commit, environment, and changed results |

Exported schema counts describe how much interface glue exists. Use Rust-only test results to decide whether a checkpoint is complete. Keep file counts for tracing code provenance.

## Reproduce the current baseline

With Rust, Clippy, rustfmt, and Python available, run these commands in an isolated Python environment.

```sh
python3 -m pip install torch==2.9.0 safetensors==0.7.0 pyyaml==6.0.3
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --all-targets
python3 scripts/operator_coverage.py
python3 tests/operator_fixtures.py
python3 tests/pytorch_parity.py
```

Run the file inventory separately with an initialized PyTorch `v2.9.0` checkout and its pinned submodules. The packaged ATen inventory above uses the installed reference wheel.

```sh
python3 scripts/file_inventory.py --upstream /path/to/pytorch
```
