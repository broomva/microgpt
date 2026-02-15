# microgpt

The most atomic way to train and inference a GPT in Rust. Ported from @karpathy's microgpt.

## Usage

### Train

```bash
cargo run --release -- train
```

### Inference

```bash
cargo run --release -- infer -c <checkpoint>
```
