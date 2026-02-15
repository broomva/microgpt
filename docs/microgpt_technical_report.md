# microgpt-rs

## A Pure Rust GPT Implementation

**Technical Architecture, Current State & Apple Silicon Performance Roadmap**

*Based on @karpathy's microgpt.py*
*Repository: github.com/broomva/microgpt*
*February 2026*

---

## 1. Executive Summary

This document covers the design, current implementation, and forward-looking performance roadmap for microgpt-rs: a pure Rust port of Andrej Karpathy's microgpt, the 200-line Python script that distills the complete algorithmic essence of GPT training and inference into its simplest possible form.

The project has progressed through three major phases:

- **Phase 1** — Faithful Rust port of the scalar autograd engine, GPT-2 architecture, Adam optimizer, and character-level tokenizer. Single file, zero dependencies.
- **Phase 2** — Modular restructuring into 7 focused modules with full CLI via clap. Every hyperparameter exposed as a flag.
- **Phase 3** — MLOps layer: binary checkpointing with atomic writes, graceful Ctrl+C shutdown, train/val split, early stopping, EMA-smoothed metrics with CSV export, deterministic replay verification, and five subcommands (train, resume, infer, replay, inspect).

The current implementation is algorithmically complete and operationally robust, but it is not performance-optimized. It operates on scalar values with heap-allocated autograd nodes, making it orders of magnitude slower than PyTorch. The remainder of this document details exactly why, and presents a phased roadmap to reach Apple Silicon GPU-level performance through contiguous tensor operations, Accelerate framework BLAS integration, and Metal compute shaders.

---

## 2. Current Architecture

### 2.1 Module Overview

The codebase is organized into 10 focused modules, each with a single responsibility:

| Module | Responsibility | Key Types / Functions |
|---|---|---|
| `autograd.rs` | Scalar computation graph | `Value`, `backward()`, add/mul/exp/log/relu |
| `model.rs` | GPT-2 architecture | `Gpt`, `forward()`, `linear`, `softmax`, `rmsnorm` |
| `train.rs` | Training loop + Adam | `Adam`, `train()`, `eval_loss()` |
| `checkpoint.rs` | Binary save/load | `Checkpoint`, `save()`, `load()`, `rotate()` |
| `metrics.rs` | Loss tracking + CSV | `MetricsLogger`, `log_train()`, `save_csv()` |
| `tokenizer.rs` | Char-level encoding | `Tokenizer`, `encode_doc()`, `decode()` |
| `cli.rs` | CLI flags + subcommands | `Cli`, `Commands` (train/resume/infer/replay/inspect) |
| `infer.rs` | Temperature sampling | `generate()` |
| `rng.rs` | Deterministic PRNG | `Rng` (xorshift64*), `state()`/`restore()` |
| `main.rs` | Orchestration | `cmd_train`, `cmd_resume`, `cmd_infer`, `cmd_replay`, `cmd_inspect` |

### 2.2 Autograd Engine

The autograd engine is a direct Rust translation of Karpathy's micrograd. Each scalar value in the computation graph is represented as:

```rust
struct Value(Rc<RefCell<ValueInner>>)
```

where `ValueInner` contains the forward data, accumulated gradient, a `Vec` of child `Value` pointers, and a `Vec` of local gradient floats. Operator overloading is implemented on `&Value` references for add, mul, sub, div, neg, with unary operations (exp, log, relu, powf) as methods.

The `backward()` method performs reverse-mode autodiff by building a topological sort of the computation graph using pointer identity (`Rc::as_ptr`), then propagating gradients from the loss back to all leaf parameters via the chain rule. This is algorithmically identical to PyTorch's `loss.backward()`.

### 2.3 Model Architecture

The GPT follows GPT-2 with minor simplifications matching Karpathy's choices:

- RMSNorm instead of LayerNorm (no learned scale/bias)
- ReLU instead of GeLU activation in the MLP block
- No bias terms in any linear projections
- Explicit KV cache built incrementally (one token at a time)
- Default configuration: 16-dim embeddings, 4 heads, 1 layer, 16-token context

The forward pass processes one token per call, making it natural for both training (where the KV cache accumulates live autograd nodes for backprop) and inference (where only the scalar data flows forward).

### 2.4 MLOps Infrastructure

#### Checkpointing

Checkpoints are binary files with a magic header (`UGPT_CKP`), version field, and packed little-endian data. They store the complete training state: all model parameters, Adam first and second moment buffers, RNG state, architecture metadata, and early-stopping counters. Writes are atomic (temp file + rename) to prevent corruption on crash. A rotation policy keeps only the N most recent checkpoints on disk.

#### Graceful Shutdown

A Ctrl+C signal handler (via the `ctrlc` crate) sets an `AtomicBool` flag. The training loop checks this flag after each step and, if set, saves a checkpoint, flushes metrics, and exits cleanly. This means you never lose more than one step of training.

#### Validation & Early Stopping

The dataset is split into train/val sets by a configurable ratio (default 10%). Validation loss is computed periodically by running forward passes without building the autograd graph. If validation loss doesn't improve for N consecutive evaluations (patience), training stops early. The best checkpoint is preserved separately.

#### Deterministic Replay

The RNG state is saved in every checkpoint. The `replay` subcommand re-initializes the model from the same seed, re-shuffles the dataset identically, replays training for the same number of steps, and then compares every parameter against the checkpoint to verify bit-for-bit reproducibility.

---

## 3. Performance Analysis: Why It's Slow

### 3.1 The Scalar Autograd Problem

The fundamental performance bottleneck is that every floating-point number in the computation graph is individually heap-allocated inside an `Rc<RefCell<ValueInner>>`. A single 16-dimensional dot product creates approximately 48 `Value` nodes on the heap, each carrying:

- An `Rc` control block (16 bytes of reference count overhead)
- A `RefCell` with its borrow flag (8 bytes)
- The `ValueInner` struct: `data` (f64), `grad` (f64), `children` (Vec with 24-byte header + heap), `local_grads` (Vec with 24-byte header + heap)

This means a single `Value` node costs roughly 120–200 bytes of scattered heap memory, versus 8 bytes for a raw f64 in a contiguous tensor. The memory overhead alone is 15–25x, and the cache locality is catastrophic.

### 3.2 Quantified Performance Gap

The following table estimates relative throughput for the default 4,192-parameter model on Apple Silicon hardware:

| Implementation | Relative Speed | Estimated | Why |
|---|---|---|---|
| Current (scalar autograd) | **1x** (baseline) | ~3 sec/step | One heap alloc per f64, no SIMD |
| Contiguous tensors + SIMD | **~100x** | ~30 ms/step | Cache-friendly, NEON auto-vectorized |
| + Accelerate BLAS (AMX) | **~500x** | ~6 ms/step | Apple's matrix multiply coprocessor |
| + Metal GPU compute | **~5,000x** | ~0.6 ms/step | Parallel across GPU shader cores |
| PyTorch MPS (reference) | **~5,000x** | ~0.6 ms/step | Mature Metal backend, fused kernels |

Estimates are for the default 4,192-parameter model on an M1 Pro. Larger models would see even greater relative speedups from vectorization and GPU parallelism.

### 3.3 Root Causes (Detailed)

#### Memory layout

Parameters are stored as `Vec<Vec<Value>>`, where each `Value` is a pointer to a separate heap allocation. The CPU cache prefetcher cannot predict these scattered accesses. A contiguous f32 tensor would allow the entire parameter set (4,192 × 4 bytes = ~16 KB) to live in L1 cache.

#### No vectorization

Apple Silicon M-series chips have 128-bit NEON SIMD registers that can process 4 f32 values per instruction. The AMX (Apple Matrix Extension) coprocessor can do 32×32 matrix multiplies in hardware. Our code processes one f64 at a time through virtual dispatch on `Rc<RefCell>`.

#### No GPU

The GPU on an M1 Pro has 16 cores running at ~1.3 GHz, capable of ~2.6 TFLOPS in f32. Our code uses zero of this. Metal compute shaders can dispatch thousands of threads for matmul, attention, and element-wise operations in parallel.

#### f64 vs f32

ML training universally uses f32 (or even f16/bf16). Our code uses f64, which halves the SIMD throughput and doubles memory bandwidth. Metal's GPU cores are optimized for f32.

---

## 4. Apple Silicon Compute Architecture

Apple Silicon SoCs (M1 through M4) integrate three distinct compute surfaces, each optimal for different workload patterns:

### 4.1 CPU: NEON + AMX

The performance cores support 128-bit NEON SIMD (processing 4×f32 or 2×f64 per instruction) and the AMX coprocessor for hardware-accelerated matrix multiplication. The AMX is exposed through Apple's Accelerate framework, specifically the BLAS (`cblas_sgemm`) and vDSP interfaces. From Rust, this is accessed via FFI:

```rust
extern { fn cblas_sgemm(order: i32, transA: i32, ...); }
```

The AMX path is the single highest-impact optimization for our model. A 16×16 matrix multiply that currently takes thousands of scalar operations becomes a single `cblas_sgemm` call completing in microseconds.

### 4.2 GPU: Metal

Apple's GPU cores run Metal Shading Language (MSL) compute kernels. Metal is accessed from Rust through the `metal-rs` crate (safe Rust bindings to the Metal Objective-C API) or through raw `objc` FFI. Key characteristics:

- M1 Pro: 16 GPU cores, ~2.6 TFLOPS f32
- M3 Max: 40 GPU cores, ~14.2 TFLOPS f32
- M4 Max: 40 GPU cores, ~17.5 TFLOPS f32
- Unified memory architecture: CPU and GPU share the same physical RAM, so buffer copies are near-zero cost (`MTLResourceStorageModeShared`)

Apple's unified memory is a major advantage over discrete GPU systems, where PCIe transfers are a bottleneck. Tensors allocated in shared memory are accessible from both CPU and GPU without copying.

### 4.3 Neural Engine (ANE)

The ANE is a fixed-function ASIC optimized for inference of CoreML models. It achieves very high throughput (up to 38 TOPS on M4 Max) but has significant limitations:

- Only accessible through CoreML / BNNS frameworks
- No custom operator support (fixed set of layer types)
- Not suitable for custom training loops
- Cannot backpropagate through it

The ANE is not a viable target for microgpt's custom training. However, once a model is trained, it could theoretically be exported to CoreML format for fast inference on the ANE. This is a low-priority optimization.

---

## 5. Apple Silicon Performance Roadmap

The roadmap is structured as four phases, each delivering a measurable speedup while building on the previous phase. The key principle is: replace the scalar autograd with a tensor-based system, then progressively move compute to faster hardware surfaces.

### 5.1 Phase 1: Contiguous Tensor Engine (Target: ~100x)

**Goal:** Replace `Rc<RefCell<Value>>` with a flat f32 buffer and shape metadata. Implement tensor-level operations (matmul, add, element-wise) with in-memory contiguity.

#### Tensor type design

```rust
pub struct Tensor {
    data: Vec<f32>,       // contiguous storage
    shape: Vec<usize>,    // [rows, cols] or [batch, rows, cols]
    strides: Vec<usize>,  // for view/reshape without copying
    requires_grad: bool,
}
```

#### Tape-based autograd

Instead of building a graph of individual scalar nodes, record operations on a linear tape:

```rust
pub struct Tape {
    ops: Vec<TapeEntry>,  // (op_kind, input_indices, output_index)
    tensors: Vec<Tensor>, // arena of all intermediate tensors
}
```

Backward pass walks the tape in reverse, calling gradient functions for each recorded operation. This eliminates all `Rc`/`RefCell` overhead and keeps memory layout cache-friendly.

#### Key operations to implement

| Operation | Forward | Backward |
|---|---|---|
| `matmul(A, B)` | C[i][j] = Σ A[i][k] * B[k][j] | dA = dC @ Bᵀ, dB = Aᵀ @ dC |
| `add(A, B)` | C = A + B (element-wise) | dA = dC, dB = dC |
| `relu(A)` | C[i] = max(0, A[i]) | dA[i] = dC[i] if A[i] > 0 |
| `softmax(A)` | exp(aᵢ) / Σ exp(aⱼ) | Jacobian-vector product |
| `rmsnorm(A)` | aᵢ / sqrt(mean(a²) + ε) | Chain through scale computation |
| `log_softmax(A)` | Fused log + softmax | Numerically stable combined grad |

#### Estimated module structure

```
src/tensor/
    mod.rs          // Tensor struct, shape, strides
    ops.rs          // Element-wise: add, mul, relu, exp, log
    matmul.rs       // Naive matmul (loop-based, ~100x baseline)
    autograd.rs     // Tape, TapeEntry, backward()
```

### 5.2 Phase 2: Accelerate Framework BLAS (Target: ~500x)

**Goal:** Replace the naive loop-based matmul with Apple's Accelerate framework, which dispatches to the AMX coprocessor for hardware matrix multiply.

This is the highest bang-for-buck optimization. Matmul dominates the compute in transformer models (attention QKV projections, MLP up/down projections, output head). A single FFI call replaces thousands of multiply-accumulate loops.

#### FFI binding

```rust
// link against Accelerate.framework
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32, transA: i32, transB: i32,
        m: i32, n: i32, k: i32,
        alpha: f32, a: *const f32, lda: i32,
        b: *const f32, ldb: i32,
        beta: f32, c: *mut f32, ldc: i32,
    );
}
```

#### Additional Accelerate operations

- `vDSP_vadd` / `vDSP_vmul`: vectorized element-wise add/multiply
- `vDSP_sve`: vectorized sum (for normalization)
- `vDSP_vdist`: vectorized distance (for attention scores)
- `vvexpf` / `vvlogf`: vectorized exp/log (for softmax)

#### Estimated module structure

```
src/tensor/
    blas.rs          // Accelerate FFI bindings
    matmul.rs        // Dispatch: use BLAS when available
    vdsp.rs          // Vectorized element-wise via vDSP
```

### 5.3 Phase 3: Metal GPU Compute (Target: ~5,000x)

**Goal:** Move the entire forward and backward pass onto the GPU using Metal compute shaders, leveraging Apple's unified memory to avoid CPU↔GPU data transfers.

#### Architecture

The Metal backend wraps Apple's Metal API (via the `metal-rs` crate or raw `objc`) and manages GPU resources:

```
src/metal/
    device.rs        // MTLDevice, command queue, buffer pool
    kernels.rs       // Precompiled .metallib shader loading
    buffer.rs        // GpuTensor: MTLBuffer + shape metadata
    ops.rs           // Dispatch: matmul, softmax, rmsnorm, relu
    autograd.rs      // GPU-side tape-based backward pass
```

#### Metal compute shaders (MSL)

Each operation becomes a Metal kernel dispatched across GPU thread groups:

```metal
// matmul.metal
kernel void matmul(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M      [[buffer(3)]],
    constant uint& N      [[buffer(4)]],
    constant uint& K      [[buffer(5)]],
    uint2 gid              [[thread_position_in_grid]]
) {
    if (gid.x >= N || gid.y >= M) return;
    float sum = 0.0;
    for (uint k = 0; k < K; k++)
        sum += A[gid.y * K + k] * B[k * N + gid.x];
    C[gid.y * N + gid.x] = sum;
}
```

#### Unified memory advantage

On Apple Silicon, CPU and GPU share the same physical DRAM. Metal buffers created with `MTLResourceStorageModeShared` are accessible from both sides without explicit copy. This eliminates the PCIe transfer bottleneck that plagues NVIDIA CUDA workflows and makes it practical to fall back to CPU for operations not yet ported to Metal.

#### MPS (Metal Performance Shaders)

Apple provides pre-optimized Metal kernels via MPS for common operations including matrix multiply (`MPSMatrixMultiplication`), convolution, and normalization. Where available, dispatching to MPS is preferable to hand-written kernels, as Apple tunes them per-chip-generation.

### 5.4 Phase 4: Advanced Optimizations

Once the core Metal backend is functional, several advanced techniques can push performance further:

#### Kernel fusion

Instead of dispatching separate Metal kernels for softmax(QKᵀ/√d) @ V, fuse the entire attention computation into a single kernel that keeps intermediate values in threadgroup (shared) memory. This is the approach taken by FlashAttention and MLX.

#### f16 / bf16 precision

Apple's GPU cores have native f16 support with 2x throughput versus f32. Training in mixed precision (f16 forward, f32 accumulation for gradients) can nearly double throughput. Metal supports half-precision natively.

#### Batched training

The current implementation processes one document per step. Batching multiple documents together increases arithmetic intensity and GPU utilization. This requires padding sequences to equal length and masking attention appropriately.

#### Operator graph compilation

Record the sequence of Metal kernel dispatches into a reusable command buffer (`MTLIndirectCommandBuffer`) or use Metal's GPU-driven pipeline. This amortizes CPU-side dispatch overhead when the graph structure is static across steps.

---

## 6. Rust ML Ecosystem: Build vs. Integrate

Before building a custom Metal backend, it's worth evaluating existing Rust ML frameworks that already solve parts of this problem:

| Framework | Metal Support | Autograd | Trade-off |
|---|---|---|---|
| **candle** (HF) | Yes (Metal backend) | Yes (tensor-level) | Production-ready, less educational |
| **burn** | Yes (WGPU + Metal) | Yes (tape-based) | Backend-agnostic, heavier abstraction |
| **dfdx** | No (CPU + CUDA) | Yes (compile-time shapes) | Type-safe, no Apple GPU path |
| **MLX** (Apple) | Native Metal | Yes (lazy eval) | C++ core, Python/Swift API, no Rust |
| **Custom** (this project) | To be built | Scalar → Tensor | Maximum learning, full control |

The pragmatic middle ground is to use candle or burn as a reference implementation while building the custom tensor/Metal layer incrementally. This allows validating correctness against a known-good framework at each phase.

A hybrid approach is also viable: use candle's Metal backend for the core tensor operations while keeping the custom GPT architecture, training loop, and MLOps infrastructure. This would give near-optimal performance with minimal custom GPU code.

---

## 7. Implementation Plan

### 7.1 Phase 1: Tensor Engine (Weeks 1–2)

Deliverables:

- Tensor struct with contiguous f32 storage, shape, strides
- Naive (loop-based) matmul, element-wise ops, softmax, rmsnorm
- Tape-based autograd recording and backward pass
- GPT model rewritten against Tensor API (`model_tensor.rs`)
- Correctness tests: compare outputs against scalar autograd at each operation

**Success metric:** 1,000 training steps complete in under 30 seconds (vs. current ~50 minutes), identical loss trajectory.

### 7.2 Phase 2: Accelerate BLAS (Week 3)

Deliverables:

- FFI bindings to `cblas_sgemm`, `cblas_sgemv`
- FFI bindings to vDSP vectorized ops (`vadd`, `vmul`, `sve`, `vvexpf`)
- Conditional compilation: `#[cfg(target_os = "macos")]` gates BLAS path
- Fallback to naive ops on Linux/Windows
- Benchmark harness comparing naive vs. BLAS vs. scalar baseline

**Success metric:** 1,000 steps in under 6 seconds. Matmul accounts for <20% of profile (down from >80%).

### 7.3 Phase 3: Metal GPU (Weeks 4–6)

Deliverables:

- Metal device initialization and command queue management
- `GpuTensor` type wrapping `MTLBuffer` with shared memory mode
- Metal compute shaders for: matmul, element-wise ops, softmax, rmsnorm, attention
- GPU-side forward pass (CPU dispatches, GPU executes)
- GPU-side backward pass (gradient kernels for each forward op)
- Hybrid execution: small ops on CPU/BLAS, large ops on GPU

**Success metric:** 1,000 steps in under 1 second. Full training on the names dataset completes in seconds, not minutes.

### 7.4 Phase 4: Production Hardening (Weeks 7–8)

Deliverables:

- Fused attention kernel (FlashAttention-style)
- f16 mixed-precision training support
- Batched training (multiple documents per step)
- Benchmark suite: M1, M2 Pro, M3 Max, M4 across model sizes
- Feature-gated compilation: `--features metal`, `--features accelerate`
- Documentation: architecture guide, performance tuning, contributing

---

## 8. CLI Reference

### 8.1 Subcommands

```bash
microgpt                    # Train from scratch (default)
microgpt train              # Explicit train command
microgpt resume <ckpt>      # Resume from checkpoint
microgpt infer <ckpt>       # Inference only from checkpoint
microgpt replay <ckpt>      # Deterministic replay + verification
microgpt inspect <ckpt>     # Print checkpoint metadata
```

### 8.2 Architecture Flags

| Flag | Default | Description |
|---|---|---|
| `--n-embd` | 16 | Embedding dimension |
| `--n-head` | 4 | Number of attention heads |
| `--n-layer` | 1 | Transformer layers |
| `--block-size` | 16 | Maximum sequence length (context window) |
| `--init-std` | 0.08 | Parameter initialization std dev |

### 8.3 Training Flags

| Flag | Default | Description |
|---|---|---|
| `-s, --steps` | 1000 | Number of training steps |
| `--lr` | 0.01 | Learning rate (linearly decayed) |
| `--beta1 / --beta2` | 0.85 / 0.99 | Adam momentum parameters |
| `--checkpoint-every` | 100 | Save checkpoint every N steps |
| `--keep-last` | 3 | Rotate old checkpoints, keep N |
| `--val-split` | 0.1 | Fraction held out for validation |
| `--val-every` | 50 | Validation frequency (steps) |
| `--patience` | 0 | Early stopping patience (0 = off) |
| `--run-dir` | runs | Directory for checkpoints and metrics |
| `--metrics-csv` | true | Export training metrics to CSV |

### 8.4 Inference Flags

| Flag | Default | Description |
|---|---|---|
| `-t, --temperature` | 0.5 | Sampling temperature (0, 1] |
| `-n, --num-samples` | 20 | Number of samples to generate |

---

## 9. Future: CUDA and Cross-Platform GPU

While Apple Silicon is the immediate target, the tensor abstraction being built in Phases 1–2 is designed to be backend-agnostic. Future GPU backends can be added behind a trait:

```rust
pub trait Backend {
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Tensor;
    fn softmax(&self, x: &Tensor, dim: usize) -> Tensor;
    fn relu(&self, x: &Tensor) -> Tensor;
    // ... etc
}
```

Potential backends:

- **Metal** (Apple Silicon) — Phase 3 of this roadmap
- **CUDA** (NVIDIA) — via cuBLAS FFI or wgpu compute shaders
- **Vulkan/WGPU** — cross-platform GPU via `wgpu` crate, runs on Metal, Vulkan, DX12
- **WebGPU** — browser-based training via wasm + wgpu

The WGPU path is particularly interesting as it provides a single shader language (WGSL) that compiles to Metal, Vulkan, and DX12 automatically. However, it adds an abstraction layer that may reduce peak performance versus native Metal or CUDA.

The recommended approach is: build the Metal backend first for best Apple Silicon performance, then add a WGPU backend for cross-platform portability, and optionally a CUDA backend for maximum NVIDIA performance.
