# Roadmap

This document outlines the future direction of MicroGPT.

## Short Term
- [x] **Distribution**: Release to crates.io and setup CI/CD.
- [x] **Optimization**: Integrate Apple Accelerate (BLAS) for CPU inference/training on Mac.
- [ ] **Cleanliness**: Remove remaining `allow(dead_code)` by implementing missing ops or tests.

## Mid Term (Hardware Acceleration)
- [ ] **Metal Support**: Implement a `Metal` backend using `metal-rs` or `objc2-metal` to run compute shaders on Apple Silicon GPUs.
    - Add `Device` enum (Cpu, Metal).
    - Port `matmul` to a standard MSL compute kernel.
- [ ] **CUDA Support**: Basic CUDA integration for Linux/Windows users.

## Long Term (Scaling)
- [ ] **Flash Attention**: Implement Flash Attention for memory-efficient training.
- [ ] **Quantization**: Support `i8` or `f16` inference.
- [ ] **Distributed Training**: Support multi-gpu data parallelism (DDP).

## Educational Goals
- Keep the core logic readable.
- Avoid "framework magic" – if we use a kernel, we should explain how it works or write it ourselves (e.g., writing the Metal shader manually vs linking a black box).
