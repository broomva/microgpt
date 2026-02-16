# Architecture Guide

MicroGPT differs from typical deep learning frameworks by exposing its internals plainly for educational purposes.

## Core Components

### 1. The Tensor Engine (`src/tensor`)
Unlike the original Python `microgpt` which used a scalar-value autograd engine, this Rust port uses a **Contiguous Tensor** approach.

- **Storage**: `Vec<f32>` stores the raw data for the entire tensor.
- **Shape & Strides**: Standard n-dimensional array layout (Row-Major).
- **Interior Mutability**: Uses `Rc<RefCell<TensorInner>>` to share tensor data and gradients across the computation graph.

```rust
pub struct Tensor {
    // Shared pointer to the actual data and graph node
    pub(crate) inner: Rc<RefCell<TensorInner>>,
}

pub(crate) struct TensorInner {
    pub data: Vec<f32>,
    pub grad: Option<Vec<f32>>, // Populated only if requires_grad=true
    pub ctx: Option<Context>,   // Stores parent nodes for backward pass
    // ...
}
```

### 2. Autograd (`Tape-based`)
We implement **Reverse-Mode Automatic Differentiation**.

1.  **Forward Pass**: As operations (Add, Mul, MatMul) are called, they compute the output data immediately.
2.  **Graph Construction**: If inputs require gradients, the operation creates a `Context` node linking the output to its parents and storing a closure for the backward pass.
3.  **Backward Pass**: check `src/tensor/mod.rs` -> `backward()`.
    - Performs a topological sort of the graph.
    - Iterates in reverse order.
    - Calls the stored closure to propagate gradients from output to inputs.

### 3. GPT Model (`src/model.rs`)
The model mimics the GPT-2 architecture:
- **Embeddings**: `wte` (Token embeddings) + `wpe` (Positional embeddings).
- **Blocks**: Stack of Transformer blocks.
    - **LayerNorms**: Pre-normalization.
    - **Attention**: Multi-head causal self-attention.
    - **MLP**: Feed-forward network (4x expansion).

### 4. Ownership & Lifetimes
Rust's ownership model is challenging for graph structures. We solve this by:
- **Shared Ownership**: `Rc` allows multiple parts of the graph (and the optimizer) to hold references to the same weights.
- **Runtime Mutability**: `RefCell` allows us to update gradients (during backward) and weights (during step) without exclusive compile-time mutable references.
- **Cycle prevention**: The graph is a DAG (Directed Acyclic Graph). We rely on `Drop` to clean up the graph after each iteration (the `tape` is effectively the connected component from the loss).

## Hardware Acceleration
On macOS, we link against the **Accelerate** framework.
- `src/build.rs`: Instructs cargo to link `framework=Accelerate`.
- `src/tensor/ops.rs`: Uses `cfg(target_os = "macos")` to swap the naive matrix multiplication loop for `cblas_sgemm`.
