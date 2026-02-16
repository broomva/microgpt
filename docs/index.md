# MicroGPT Documentation

Welcome to the technical documentation for **MicroGPT**. This project is a minimalistic, educational implementation of a GPT (Generative Pre-trained Transformer) in pure Rust, designed to demystify deep learning internals.

## Project Status

**Current Version:** 0.3.0
**Stability:** Alpha / Educational

### Features Implemented
- **Tensor Engine**: A custom `Tensor` struct with contiguous `Vec<f32>` storage.
- **Autograd**: Reverse-mode automatic differentiation using a tape-based approach (DAG).
- **Model**: Full GPT-2 architecture (Embedding, LayerNorm, Causal Self-Attention, MLP).
- **Training**: Adam optimizer with weight decay fix, checkpointing, and resume capability.
- **Inference**: Autoregressive sampling with temperature control.
- **Hardware Acceleration**: 
    - **macOS**: Integrated Apple `Accelerate` framework (BLAS) for optimized matrix multiplication (`cblas_sgemm`).
    - **Other OS**: Fallback to naive implementation (educational, slow).

## Directory Structure

- **[Architecture](./architecture.md)**: Deep dive into the Tensor engine, Autograd, and Model ownership model.
- **[Roadmap](./roadmap.md)**: Future plans for GPU support and scaling.

## Quick Start

See the main [README](../README.md) for installation and usage instructions.
