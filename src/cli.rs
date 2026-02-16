use clap::{Parser, Subcommand};

/// The most atomic way to train and inference a GPT in pure Rust.
/// Ported from @karpathy's microgpt.py — now with MLOps.
#[derive(Parser, Debug)]
#[command(name = "microgpt", version, about)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Commands>,

    /// Path to the input dataset (one document per line)
    #[arg(short, long, default_value = "input.txt")]
    pub input: String,

    /// URL to download the dataset from if input file is missing
    #[arg(
        long,
        default_value = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"
    )]
    pub download_url: String,

    /// Random seed for reproducibility
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    // ── Model architecture ───────────────────────────────────────────────
    /// Embedding dimension
    #[arg(long, default_value_t = 16)]
    pub n_embd: usize,

    /// Number of attention heads
    #[arg(long, default_value_t = 4)]
    pub n_head: usize,

    /// Number of transformer layers
    #[arg(long, default_value_t = 1)]
    pub n_layer: usize,

    /// Maximum sequence length (context window)
    #[arg(long, default_value_t = 16)]
    pub block_size: usize,

    /// Standard deviation for parameter initialization
    #[arg(long, default_value_t = 0.08)]
    pub init_std: f64,

    // ── Training ─────────────────────────────────────────────────────────
    /// Number of training steps
    #[arg(short = 's', long, default_value_t = 1000)]
    pub steps: usize,

    /// Learning rate
    #[arg(long, default_value_t = 0.01)]
    pub lr: f64,

    /// Adam beta1 (momentum)
    #[arg(long, default_value_t = 0.85)]
    pub beta1: f64,

    /// Adam beta2 (RMSprop)
    #[arg(long, default_value_t = 0.99)]
    pub beta2: f64,

    /// Adam epsilon
    #[arg(long, default_value_t = 1e-8)]
    pub eps: f64,

    /// Print loss every N steps (0 = every step)
    #[arg(long, default_value_t = 0)]
    pub log_every: usize,

    // ── Checkpointing ────────────────────────────────────────────────────
    /// Directory for checkpoints, metrics, and run artifacts
    #[arg(long, default_value = "runs")]
    pub run_dir: String,

    /// Save a checkpoint every N steps (0 = disabled)
    #[arg(long, default_value_t = 100)]
    pub checkpoint_every: usize,

    /// Keep only the last N checkpoints (0 = keep all)
    #[arg(long, default_value_t = 3)]
    pub keep_last: usize,

    /// Resume training from this checkpoint file
    #[arg(long)]
    pub resume: Option<String>,

    // ── Validation & early stopping ──────────────────────────────────────
    /// Fraction of docs reserved for validation (0.0 = no validation)
    #[arg(long, default_value_t = 0.1)]
    pub val_split: f64,

    /// Run validation every N steps (0 = disabled)
    #[arg(long, default_value_t = 50)]
    pub val_every: usize,

    /// Number of validation documents to evaluate each time
    #[arg(long, default_value_t = 50)]
    pub val_samples: usize,

    /// Stop training if val loss hasn't improved in N evals (0 = disabled)
    #[arg(long, default_value_t = 0)]
    pub patience: usize,

    // ── Metrics ──────────────────────────────────────────────────────────
    /// Export training metrics to CSV
    #[arg(long, default_value_t = true)]
    pub metrics_csv: bool,

    // ── Inference ────────────────────────────────────────────────────────
    /// Sampling temperature (0, 1]; lower = more conservative
    #[arg(short, long, default_value_t = 0.5)]
    pub temperature: f64,

    /// Number of samples to generate after training
    #[arg(short = 'n', long, default_value_t = 20)]
    pub num_samples: usize,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Train a new model (default behavior)
    Train,
    /// Resume training from a checkpoint
    Resume {
        /// Path to checkpoint file
        checkpoint: String,
        /// Additional steps to train beyond the checkpoint
        #[arg(long, default_value_t = 500)]
        extra_steps: usize,
    },
    /// Run inference only from a checkpoint
    Infer {
        /// Path to checkpoint file
        checkpoint: String,
        /// Number of samples to generate
        #[arg(short = 'n', long, default_value_t = 20)]
        num_samples: usize,
        /// Sampling temperature
        #[arg(short, long, default_value_t = 0.5)]
        temperature: f64,
    },
    /// Replay training from step 0 for exact reproducibility
    Replay {
        /// Path to checkpoint to verify against
        checkpoint: String,
    },
    /// Inspect a checkpoint file
    Inspect {
        /// Path to checkpoint file
        checkpoint: String,
    },
}

impl Cli {
    pub fn head_dim(&self) -> usize {
        assert!(
            self.n_embd.rem_euclid(self.n_head) == 0,
            "n_embd ({}) must be divisible by n_head ({})",
            self.n_embd,
            self.n_head
        );
        self.n_embd / self.n_head
    }

    /// Effective log interval: 0 means every step
    pub fn effective_log_every(&self) -> usize {
        if self.log_every == 0 {
            1
        } else {
            self.log_every
        }
    }
}
