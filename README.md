# MicroGPT

[![CI](https://github.com/broomva/microgpt/actions/workflows/ci.yml/badge.svg)](https://github.com/broomva/microgpt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**MicroGPT** is a minimalistic, educational implementation of a GPT (Generative Pre-trained Transformer) in pure Rust. It features a custom tensor engine with a tape-based autograd system, verifying the core principles of deep learning without heavy external frameworks like PyTorch or TensorFlow.

Ported from [@karpathy's microgpt](https://github.com/karpathy/microgpt), this project demonstrates:
- **Autograd from scratch**: A reverse-mode automatic differentiation engine.
- **Contiguous Memory**: Efficient `Vec<f32>` based tensor storage.
- **Hardware Acceleration**: Apple Accelerate (BLAS) integration on macOS.

## Installation

Ensure you have [Rust installed](https://rustup.rs/).

```bash
git clone https://github.com/broomva/microgpt.git
cd microgpt
cargo build --release
```

## Usage

### Training
Train a GPT model on the `shakespeare` dataset. The dataset will be downloaded automatically if not present.

```bash
cargo run --release -- train
```

**Options:**
- `--steps <N>`: Number of training steps (default: 100).
- `--batch-size <N>`: Batch size (default: 64).
- `--lr <F>`: Learning rate (default: 1e-3).

### Inference
Generate text from a trained checkpoint.

```bash
cargo run --release -- infer -c runs/ckpt_step_000020.bin
```

**Options:**
- `--temperature <F>`: Sampling temperature (default: 1.0).
- `--num-samples <N>`: Number of samples to generate.

## Project Structure

- `src/tensor`: Core tensor engine and autograd implementation.
- `src/model.rs`: GPT model architecture definition.
- `src/train.rs`: Training loop and optimizer.
- `src/infer.rs`: Inference and sampling logic.

## License

MIT

