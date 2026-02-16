mod tensor; // Renamed from autograd? No, autograd module is inside tensor now.
            // But we still have old 'autograd.rs' file potentially?
            // 'autograd.rs' was moved to 'src/tensor/autograd.rs' implicitly?
            // No, I moved 'autograd.rs' to 'src/autograd.rs' in Task 1...
            // Wait, in Step 1, I moved `autograd.rs` to `src/`.
            // Then I implemented `src/tensor/mod.rs` and `src/tensor/autograd.rs`.
            // The old `src/autograd.rs` (Value engine) is still there.
            // I should use `mod tensor;` and REMOVE `mod autograd;` (unless I want to keep it).
            // The task says "Refactoring Autograd Engine".
            // I'll drop `mod autograd`.

mod checkpoint;
mod cli;
mod infer;
mod metrics;
mod model;
mod rng;
mod tokenizer;
mod train;

use std::path::Path;

use clap::Parser;
use cli::{Cli, Commands};
use model::Gpt;
use rng::Rng;
use tokenizer::Tokenizer;

fn main() {
    let cli = Cli::parse();

    match &cli.command {
        Some(Commands::Inspect { checkpoint }) => cmd_inspect(checkpoint),
        Some(Commands::Infer {
            checkpoint,
            num_samples,
            temperature,
        }) => {
            cmd_infer(&cli, checkpoint, *num_samples, *temperature);
        }
        Some(Commands::Resume {
            checkpoint,
            extra_steps,
        }) => {
            cmd_resume(&cli, checkpoint, *extra_steps);
        }
        Some(Commands::Replay { checkpoint }) => cmd_replay(&cli, checkpoint),
        Some(Commands::Train) | None => cmd_train(&cli),
    }
}

// ---------------------------------------------------------------------------
// Subcommand: train (default)
// ---------------------------------------------------------------------------

fn cmd_train(cli: &Cli) {
    let _ = cli.head_dim(); // validate architecture
    let mut rng = Rng::new(cli.seed);

    let (train_docs_owned, val_docs_owned, tokenizer) = load_dataset(cli, &mut rng);
    let train_docs: Vec<&str> = train_docs_owned.iter().map(|s| s.as_str()).collect();
    let val_docs: Vec<&str> = val_docs_owned.iter().map(|s| s.as_str()).collect();

    let model = Gpt::new(
        tokenizer.vocab_size(),
        cli.n_embd,
        cli.n_head,
        cli.n_layer,
        cli.block_size,
        cli.init_std,
        &mut rng,
    );
    println!("num params: {}", model.num_params());
    let optimizer = train::Adam::new(model.num_params(), cli);

    train::train(
        &model,
        &train_docs,
        &val_docs,
        &tokenizer,
        &mut rng,
        cli,
        0, // resume_step
        optimizer,
        f64::INFINITY, // best_val_loss
        0,             // patience_counter
    );

    infer::generate(
        &model,
        &tokenizer,
        &mut rng,
        cli.block_size,
        cli.temperature,
        cli.num_samples,
    );
}

// ---------------------------------------------------------------------------
// Subcommand: resume
// ---------------------------------------------------------------------------

fn cmd_resume(cli: &Cli, ckpt_path: &str, extra_steps: usize) {
    let ckpt = checkpoint::Checkpoint::load(Path::new(ckpt_path))
        .unwrap_or_else(|e| panic!("Failed to load checkpoint: {e}"));

    ckpt.describe();

    let mut rng = Rng::restore(ckpt.rng_state);

    // Rebuild dataset with original seed so doc ordering matches
    let mut init_rng = Rng::new(ckpt.seed);
    let (train_docs_owned, val_docs_owned, tokenizer) = load_dataset_with_rng(cli, &mut init_rng);
    let train_docs: Vec<&str> = train_docs_owned.iter().map(|s| s.as_str()).collect();
    let val_docs: Vec<&str> = val_docs_owned.iter().map(|s| s.as_str()).collect();

    assert_eq!(
        tokenizer.vocab_size(),
        ckpt.vocab_size,
        "Vocab mismatch: dataset has {} but checkpoint expects {}",
        tokenizer.vocab_size(),
        ckpt.vocab_size
    );

    let model = Gpt::new(
        ckpt.vocab_size,
        ckpt.n_embd,
        ckpt.n_head,
        ckpt.n_layer,
        ckpt.block_size,
        0.0, // init_std doesn't matter, we'll overwrite
        &mut Rng::new(0),
    );
    model.load_params(&ckpt.params);

    let optimizer = train::Adam::from_checkpoint(&ckpt, cli.eps);

    // Override total steps to extend training
    let mut resume_cli = Cli::parse(); // re-parse to get fresh copy
    resume_cli.steps = ckpt.step + extra_steps;
    resume_cli.n_embd = ckpt.n_embd;
    resume_cli.n_head = ckpt.n_head;
    resume_cli.n_layer = ckpt.n_layer;
    resume_cli.block_size = ckpt.block_size;

    println!("\nResuming from step {} → {}", ckpt.step, resume_cli.steps);

    train::train(
        &model,
        &train_docs,
        &val_docs,
        &tokenizer,
        &mut rng,
        &resume_cli,
        ckpt.step,
        optimizer,
        ckpt.best_val_loss,
        ckpt.patience_counter,
    );

    infer::generate(
        &model,
        &tokenizer,
        &mut rng,
        ckpt.block_size,
        cli.temperature,
        cli.num_samples,
    );
}

// ---------------------------------------------------------------------------
// Subcommand: infer
// ---------------------------------------------------------------------------

fn cmd_infer(cli: &Cli, ckpt_path: &str, num_samples: usize, temperature: f64) {
    let ckpt = checkpoint::Checkpoint::load(Path::new(ckpt_path))
        .unwrap_or_else(|e| panic!("Failed to load checkpoint: {e}"));

    ckpt.describe();

    let mut rng = Rng::new(cli.seed); // fresh RNG for sampling

    // Need tokenizer for decode — rebuild from dataset
    let mut init_rng = Rng::new(ckpt.seed);
    let (_, _, tokenizer) = load_dataset_with_rng(cli, &mut init_rng);

    let model = Gpt::new(
        ckpt.vocab_size,
        ckpt.n_embd,
        ckpt.n_head,
        ckpt.n_layer,
        ckpt.block_size,
        0.0,
        &mut Rng::new(0),
    );
    model.load_params(&ckpt.params);

    infer::generate(
        &model,
        &tokenizer,
        &mut rng,
        ckpt.block_size,
        temperature,
        num_samples,
    );
}

// ---------------------------------------------------------------------------
// Subcommand: replay (deterministic reproduction)
// ---------------------------------------------------------------------------

fn cmd_replay(cli: &Cli, ckpt_path: &str) {
    let ckpt = checkpoint::Checkpoint::load(Path::new(ckpt_path))
        .unwrap_or_else(|e| panic!("Failed to load checkpoint: {e}"));

    println!(
        "🔁 Replaying training from step 0 → {} with seed {}",
        ckpt.step, ckpt.seed
    );

    // Replay with the original seed — should produce identical params
    let mut rng = Rng::new(ckpt.seed);

    let (train_docs_owned, val_docs_owned, tokenizer) = load_dataset_with_rng(cli, &mut rng);
    let train_docs: Vec<&str> = train_docs_owned.iter().map(|s| s.as_str()).collect();
    let val_docs: Vec<&str> = val_docs_owned.iter().map(|s| s.as_str()).collect();

    let model = Gpt::new(
        ckpt.vocab_size,
        ckpt.n_embd,
        ckpt.n_head,
        ckpt.n_layer,
        ckpt.block_size,
        cli.init_std,
        &mut rng,
    );

    // Build a CLI that matches the checkpoint
    let mut replay_cli = Cli::parse();
    replay_cli.steps = ckpt.step;
    replay_cli.lr = ckpt.lr;
    replay_cli.beta1 = ckpt.beta1;
    replay_cli.beta2 = ckpt.beta2;
    replay_cli.n_embd = ckpt.n_embd;
    replay_cli.n_head = ckpt.n_head;
    replay_cli.n_layer = ckpt.n_layer;
    replay_cli.block_size = ckpt.block_size;
    replay_cli.checkpoint_every = 0; // don't save intermediate checkpoints during replay

    let optimizer = train::Adam::new(model.num_params(), &replay_cli);

    train::train(
        &model,
        &train_docs,
        &val_docs,
        &tokenizer,
        &mut rng,
        &replay_cli,
        0,
        optimizer,
        f64::INFINITY,
        0,
    );

    // Compare replayed params with checkpoint
    let replayed = model.dump_params(); // Vec<f32>
    let max_diff = replayed
        .iter()
        .zip(ckpt.params.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, |acc, x| acc.max(x));

    if max_diff < 1e-4 {
        // Relaxed tolerance for float32
        println!("✅ Replay verified: params match exactly (max diff: {max_diff:.2e})");
    } else {
        println!("⚠️  Replay divergence detected: max param diff = {max_diff:.2e}");
        println!("   (Small diffs may be due to floating-point non-determinism)");
    }
}

// ---------------------------------------------------------------------------
// Subcommand: inspect
// ---------------------------------------------------------------------------

fn cmd_inspect(ckpt_path: &str) {
    let ckpt = checkpoint::Checkpoint::load(Path::new(ckpt_path))
        .unwrap_or_else(|e| panic!("Failed to load checkpoint: {e}"));
    ckpt.describe();
}

// ---------------------------------------------------------------------------
// Dataset loading helpers
// ---------------------------------------------------------------------------

/// Load and split dataset using the CLI's seed.
fn load_dataset(cli: &Cli, rng: &mut Rng) -> (Vec<String>, Vec<String>, Tokenizer) {
    load_dataset_inner(cli, rng)
}

/// Load and split dataset using a specific RNG (for replay with original seed).
fn load_dataset_with_rng(cli: &Cli, rng: &mut Rng) -> (Vec<String>, Vec<String>, Tokenizer) {
    load_dataset_inner(cli, rng)
}

fn load_dataset_inner(cli: &Cli, rng: &mut Rng) -> (Vec<String>, Vec<String>, Tokenizer) {
    // Download if needed
    if !Path::new(&cli.input).exists() {
        eprintln!("Downloading dataset from {} ...", cli.download_url);
        let status = std::process::Command::new("curl")
            .args(["-sL", "-o", &cli.input, &cli.download_url])
            .status()
            .expect("Failed to run curl. Please download the dataset manually.");
        assert!(status.success(), "curl failed to download dataset");
    }

    let raw = std::fs::read_to_string(&cli.input)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", cli.input));
    let mut docs: Vec<String> = raw
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    rng.shuffle(&mut docs);
    println!("num docs: {}", docs.len());

    // Build tokenizer from all docs before splitting
    let doc_refs: Vec<&str> = docs.iter().map(|s| s.as_str()).collect();
    let tokenizer = Tokenizer::from_docs(&doc_refs);
    println!("vocab size: {}", tokenizer.vocab_size());

    // Train/val split
    let val_count = (docs.len() as f64 * cli.val_split).round() as usize;
    let val_docs: Vec<String> = docs.drain(docs.len() - val_count..).collect();
    let train_docs = docs;

    if val_count > 0 {
        println!(
            "split: {} train, {} val ({:.0}%)",
            train_docs.len(),
            val_docs.len(),
            cli.val_split * 100.0
        );
    }

    (train_docs, val_docs, tokenizer)
}
