use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::tensor::Tensor;
use crate::checkpoint::{self, Checkpoint};
use crate::cli::Cli;
use crate::metrics::MetricsLogger;
use crate::model::Gpt;
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

// ---------------------------------------------------------------------------
// Adam optimizer
// ---------------------------------------------------------------------------

pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl Adam {
    pub fn new(num_params: usize, cli: &Cli) -> Self {
        Self {
            lr: cli.lr as f32,
            beta1: cli.beta1 as f32,
            beta2: cli.beta2 as f32,
            eps: cli.eps as f32,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    /// Restore optimizer state from a checkpoint.
    pub fn from_checkpoint(ckpt: &Checkpoint, eps: f64) -> Self {
        Self {
            lr: ckpt.lr as f32,
            beta1: ckpt.beta1 as f32,
            beta2: ckpt.beta2 as f32,
            eps: eps as f32,
            m: ckpt.adam_m.clone(),
            v: ckpt.adam_v.clone(),
        }
    }

    /// Single Adam step.
    pub fn step(&mut self, params: &[Tensor], step: usize, total_steps: usize) -> f32 {
        let lr_t = self.lr * (1.0 - step as f32 / total_steps as f32);
        let mut i = 0;
        
        for p in params {
            // We need to access the gradient and data of the tensor.
            // But we need mutable access to data, and immutable to grad.
            // Tensor uses RefCell.
            
            // Check if gradient exists
            // We need to borrow inner.
            let mut p_inner = p.inner.borrow_mut();
            let crate::tensor::TensorInner { grad, data, .. } = &mut *p_inner;
            if let Some(grad) = grad {
                for (j, &g) in grad.iter().enumerate() {
                    let idx = i + j;
                    self.m[idx] = self.beta1 * self.m[idx] + (1.0 - self.beta1) * g;
                    self.v[idx] = self.beta2 * self.v[idx] + (1.0 - self.beta2) * g * g;
                    
                    let m_hat = self.m[idx] / (1.0 - self.beta1.powi((step as i32) + 1));
                    let v_hat = self.v[idx] / (1.0 - self.beta2.powi((step as i32) + 1));
                    
                    data[j] -= lr_t * m_hat / (v_hat.sqrt() + self.eps);
                }
                i += data.len();
            }
        }
        lr_t
    }
}

// ---------------------------------------------------------------------------
// Compute loss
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
            // Logits is [VocabSize]
            // Standard CrossEntropy: -log(softmax(logits)[target])
            // = -log(exp(x[target]) / sum(exp(x)))
            // = -x[target] + log(sum(exp(x)))
            
            // We can strictly use Tensor ops or extract data since no grad needed here.
            // Extracting data is faster.
            let logits_data = logits.data();
            let max_val = logits_data.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let sum_exp: f32 = logits_data.iter().map(|&x| (x - max_val).exp()).sum();
            let log_sum_exp = max_val + sum_exp.ln();
            let prob = logits_data[target_id] - log_sum_exp; // log probability
            
            total_loss += -prob as f64;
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
        params: model.dump_params().iter().map(|&x| x as f32).collect(), // Float cast implied? dump_params returns f64 currently
        // Wait, I should make model.dump_params return Vec<f32>.
        adam_m: optimizer.m.clone(),
        adam_v: optimizer.v.clone(),
        lr: optimizer.lr as f64,
        beta1: optimizer.beta1 as f64,
        beta2: optimizer.beta2 as f64,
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
        // Since we are doing graph-based AD with Tensors, we need to accumulate Loss tensor node.
        
        // We will sum losses.
        // Or accumulating loss Value?
        // Tensor AD requires `backward` on a scalar Tensor.
        // We need to construct `total_loss` Tensor.
        
        let mut total_loss = Tensor::new(vec![0.0], vec![1]).requires_grad(true); 
        // Zero init
        
        for pos_id in 0..n {
            let token_id = tokens[pos_id];
            let target_id = tokens[pos_id + 1];
            let logits = model.forward(token_id, pos_id, &mut keys, &mut vals);
            
            // Cross Entropy
            // We need `log_softmax` op? Or build it.
            // Op: `logits.log_softmax()`.
            // I implemented `log` and `softmax` separately.
            // log(softmax(x)) = x - log(sum(exp(x))).
            // Standard trick is `log_softmax` op for stability.
            // But `softmax().log()` works for Phase 1.
            let probs = logits.softmax();
            let log_probs = probs.log(); // [Vocab] inputs to log are 0..1.
            
            // Select target
            // We need `select_row` or `index`. But logits is 1D [Vocab].
            // `select_row(target_id)`? 1D tensor select_row?
            // `select_row` assumes 2D in my impl.
            // I should verify `select_row` or add `index` for 1D.
            // My `select_row` assertion: "select_row requires 2D tensor".
            // So I need to reshape logits to [1, Vocab] or add `select` op.
            let _logits_2d = log_probs.reshape(vec![1, log_probs.shape()[0]]); 
            // "select_row(0)" selects row 0 of [1, V]. Returns [V].
            // I need to select element `target_id`.
            // Workaround: `reshape([V, 1])` then `select_row(target_id)`.
            let target_val = log_probs.reshape(vec![log_probs.shape()[0], 1]).select_row(target_id); // [1]
            
            // Loss = -target_val
            let loss_term = target_val.mul_scalar(-1.0);
            
            // Accumulate
            // `total_loss = total_loss + loss_term`.
            // Note: `total_loss` shape [1]. `loss_term` shape [1].
            total_loss = total_loss.add(&loss_term);
        }

        // Mean loss
        total_loss = total_loss.mul_scalar(1.0 / n as f32);
        
        // Backward
        model.layers.iter().for_each(|l| {
            l.attn_wq.zero_grad();
            l.attn_wk.zero_grad();
            l.attn_wv.zero_grad();
            l.attn_wo.zero_grad();
            l.mlp_fc1.zero_grad();
            l.mlp_fc2.zero_grad();
        });
        model.wte.zero_grad();
        model.wpe.zero_grad();
        model.lm_head.zero_grad();

        total_loss.backward();

        // Optimizer step
        let lr_t = optimizer.step(&params, step, cli.steps);
        let train_loss = total_loss.data()[0] as f64; // Extract scalar

        metrics.log_train(step + 1, train_loss, lr_t as f64);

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

                if val_loss < best_val_loss {
                    best_val_loss = val_loss;
                    patience_counter = 0;
                    checkpoint::save_best(&cli.run_dir, step + 1);
                    print!(" ★");
                } else if cli.patience > 0 {
                    patience_counter += 1;
                    if patience_counter >= cli.patience {
                        println!();
                        eprintln!("⛔ Early stopping");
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
        let _ = metrics.save_csv(&csv_path);
    }
}
