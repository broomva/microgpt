use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::autograd::{vmul, Value};
use crate::checkpoint::{self, Checkpoint};
use crate::cli::Cli;
use crate::metrics::MetricsLogger;
use crate::model::{softmax, Gpt};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

// ---------------------------------------------------------------------------
// Adam optimizer (now public state for checkpointing)
// ---------------------------------------------------------------------------

pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

impl Adam {
    pub fn new(num_params: usize, cli: &Cli) -> Self {
        Self {
            lr: cli.lr,
            beta1: cli.beta1,
            beta2: cli.beta2,
            eps: cli.eps,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    /// Restore optimizer state from a checkpoint.
    pub fn from_checkpoint(ckpt: &Checkpoint, eps: f64) -> Self {
        Self {
            lr: ckpt.lr,
            beta1: ckpt.beta1,
            beta2: ckpt.beta2,
            eps,
            m: ckpt.adam_m.clone(),
            v: ckpt.adam_v.clone(),
        }
    }

    /// Single Adam step with linear LR decay.
    pub fn step(&mut self, params: &[Value], step: usize, total_steps: usize) -> f64 {
        let lr_t = self.lr * (1.0 - step as f64 / total_steps as f64);
        for (i, p) in params.iter().enumerate() {
            let g = p.grad();
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / (1.0 - self.beta1.powi((step + 1) as i32));
            let v_hat = self.v[i] / (1.0 - self.beta2.powi((step + 1) as i32));
            p.set_data(p.data() - lr_t * m_hat / (v_hat.sqrt() + self.eps));
            p.set_grad(0.0);
        }
        lr_t
    }
}

// ---------------------------------------------------------------------------
// Compute loss over a set of documents (no backward, used for validation)
// ---------------------------------------------------------------------------

fn eval_loss(
    model: &Gpt,
    docs: &[&str],
    tokenizer: &Tokenizer,
    block_size: usize,
    max_docs: usize,
) -> f64 {
    let num = max_docs.min(docs.len());
    let mut total_loss = 0.0;
    let mut count = 0usize;

    for doc in docs.iter().take(num) {
        let tokens = tokenizer.encode_doc(doc);
        let n = block_size.min(tokens.len() - 1);
        let (mut keys, mut vals) = model.empty_kv_cache();

        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];
            let logits = model.forward(token_id, pos_id, &mut keys, &mut vals);
            let probs = softmax(&logits);
            let prob = probs[target_id].data().max(1e-15);
            total_loss += -prob.ln();
            count += 1;
        }
    }

    if count > 0 {
        total_loss / count as f64
    } else {
        f64::INFINITY
    }
}

// ---------------------------------------------------------------------------
// Checkpoint save helper
// ---------------------------------------------------------------------------

fn save_checkpoint(
    model: &Gpt,
    optimizer: &Adam,
    rng: &Rng,
    step: usize,
    cli: &Cli,
    best_val_loss: f64,
    patience_counter: usize,
    tokenizer: &Tokenizer,
) {
    let ckpt = Checkpoint {
        step,
        total_steps: cli.steps,
        seed: cli.seed,
        rng_state: rng.state(),
        n_embd: cli.n_embd,
        n_head: cli.n_head,
        n_layer: cli.n_layer,
        block_size: cli.block_size,
        vocab_size: tokenizer.vocab_size(),
        params: model.dump_params(),
        adam_m: optimizer.m.clone(),
        adam_v: optimizer.v.clone(),
        lr: optimizer.lr,
        beta1: optimizer.beta1,
        beta2: optimizer.beta2,
        best_val_loss,
        patience_counter,
    };

    let path = checkpoint::checkpoint_path(&cli.run_dir, step);
    match ckpt.save(&path) {
        Ok(_) => eprintln!("  💾 checkpoint saved → {}", path.display()),
        Err(e) => eprintln!("  ⚠ checkpoint save failed: {e}"),
    }

    checkpoint::rotate_checkpoints(&cli.run_dir, cli.keep_last);
}

// ---------------------------------------------------------------------------
// Training entry point
// ---------------------------------------------------------------------------

/// Full training loop with MLOps: checkpointing, Ctrl+C, validation,
/// early stopping, metrics logging.
pub fn train(
    model: &Gpt,
    train_docs: &[&str],
    val_docs: &[&str],
    tokenizer: &Tokenizer,
    rng: &mut Rng,
    cli: &Cli,
    resume_step: usize,
    mut optimizer: Adam,
    mut best_val_loss: f64,
    mut patience_counter: usize,
) {
    let params = model.params();
    let log_every = cli.effective_log_every();
    let has_val = !val_docs.is_empty() && cli.val_every > 0;

    // ── Graceful Ctrl+C handling ──
    let stop_flag = Arc::new(AtomicBool::new(false));
    let flag_clone = Arc::clone(&stop_flag);
    ctrlc::set_handler(move || {
        eprintln!("\n⏸  Ctrl+C received — finishing current step and saving checkpoint...");
        flag_clone.store(true, Ordering::SeqCst);
    })
    .expect("Failed to set Ctrl+C handler");

    // ── Metrics ──
    let mut metrics = MetricsLogger::new();

    println!(
        "training: steps {} → {}, {} train docs, {} val docs",
        resume_step + 1,
        cli.steps,
        train_docs.len(),
        val_docs.len(),
    );

    for step in resume_step..cli.steps {
        // Check for graceful stop
        if stop_flag.load(Ordering::SeqCst) {
            eprintln!("⏹  Stopping at step {}...", step);
            save_checkpoint(
                model,
                &optimizer,
                rng,
                step,
                cli,
                best_val_loss,
                patience_counter,
                tokenizer,
            );
            metrics.summary();
            if cli.metrics_csv {
                let csv_path = Path::new(&cli.run_dir).join("metrics.csv");
                let _ = metrics.save_csv(&csv_path);
                eprintln!("  📊 metrics → {}", csv_path.display());
            }
            return;
        }

        // Pick a training document
        let doc = train_docs[step % train_docs.len()];
        let tokens = tokenizer.encode_doc(doc);
        let n = cli.block_size.min(tokens.len() - 1);

        // Forward pass
        let (mut keys, mut vals) = model.empty_kv_cache();
        let mut losses: Vec<Value> = Vec::with_capacity(n);

        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];
            let logits = model.forward(token_id, pos_id, &mut keys, &mut vals);
            let probs = softmax(&logits);
            let log_prob = probs[target_id].log();
            losses.push(-&log_prob);
        }

        let mut loss = Value::new(0.0);
        for l in &losses {
            loss = &loss + l;
        }
        loss = vmul(&loss, 1.0 / n as f64);

        // Backward
        loss.backward();

        // Optimizer step
        let lr_t = optimizer.step(&params, step, cli.steps);
        let train_loss = loss.data();

        metrics.log_train(step + 1, train_loss, lr_t);

        // ── Logging ──
        if (step + 1) % log_every == 0 || step == resume_step {
            print!(
                "step {:4} / {:4} | loss {:.4} | ema {:.4} | lr {:.6}",
                step + 1,
                cli.steps,
                train_loss,
                metrics.smoothed_loss(),
                lr_t,
            );

            // ── Validation ──
            if has_val && (step + 1) % cli.val_every == 0 {
                let val_loss =
                    eval_loss(model, val_docs, tokenizer, cli.block_size, cli.val_samples);
                metrics.log_val(val_loss);
                print!(" | val {val_loss:.4}");

                // Early stopping check
                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    patience_counter = 0;
                    checkpoint::save_best(&cli.run_dir, step + 1);
                    print!(" ★");
                } else if cli.patience > 0 {
                    patience_counter += 1;
                    if patience_counter >= cli.patience {
                        println!();
                        eprintln!(
                            "⛔ Early stopping: val loss hasn't improved for {} evals",
                            cli.patience
                        );
                        save_checkpoint(
                            model,
                            &optimizer,
                            rng,
                            step + 1,
                            cli,
                            best_val_loss,
                            patience_counter,
                            tokenizer,
                        );
                        break;
                    }
                }
            }
            println!();
        }

        // ── Periodic checkpoint ──
        if cli.checkpoint_every > 0 && (step + 1) % cli.checkpoint_every == 0 {
            save_checkpoint(
                model,
                &optimizer,
                rng,
                step + 1,
                cli,
                best_val_loss,
                patience_counter,
                tokenizer,
            );
        }
    }

    // ── Final checkpoint ──
    save_checkpoint(
        model,
        &optimizer,
        rng,
        cli.steps,
        cli,
        best_val_loss,
        patience_counter,
        tokenizer,
    );

    metrics.summary();

    if cli.metrics_csv {
        let csv_path = Path::new(&cli.run_dir).join("metrics.csv");
        match metrics.save_csv(&csv_path) {
            Ok(_) => eprintln!("📊 metrics → {}", csv_path.display()),
            Err(e) => eprintln!("⚠ metrics export failed: {e}"),
        }
    }
}
