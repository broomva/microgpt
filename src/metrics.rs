use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// A single logged data point.
pub struct MetricEntry {
    pub step: usize,
    pub train_loss: f64,
    pub val_loss: Option<f64>,
    pub lr: f64,
}

/// Tracks training metrics and exports to CSV.
pub struct MetricsLogger {
    entries: Vec<MetricEntry>,
    /// Exponential moving average of train loss (for smooth logging)
    ema_loss: f64,
    ema_alpha: f64,
    ema_initialized: bool,
}

impl MetricsLogger {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            ema_loss: 0.0,
            ema_alpha: 0.05, // smooth over ~20 steps
            ema_initialized: false,
        }
    }

    /// Record a training step.
    pub fn log_train(&mut self, step: usize, train_loss: f64, lr: f64) {
        if !self.ema_initialized {
            self.ema_loss = train_loss;
            self.ema_initialized = true;
        } else {
            self.ema_loss = self.ema_alpha * train_loss + (1.0 - self.ema_alpha) * self.ema_loss;
        }

        self.entries.push(MetricEntry {
            step,
            train_loss,
            val_loss: None,
            lr,
        });
    }

    /// Attach a validation loss to the most recent entry.
    pub fn log_val(&mut self, val_loss: f64) {
        if let Some(last) = self.entries.last_mut() {
            last.val_loss = Some(val_loss);
        }
    }

    /// Smoothed training loss (EMA).
    pub fn smoothed_loss(&self) -> f64 {
        self.ema_loss
    }

    /// Export all metrics to a CSV file.
    pub fn save_csv(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = fs::File::create(path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "step,train_loss,val_loss,lr")?;
        for e in &self.entries {
            let val_str = match e.val_loss {
                Some(v) => format!("{v:.6}"),
                None => String::new(),
            };
            writeln!(w, "{},{:.6},{},{:.8}", e.step, e.train_loss, val_str, e.lr)?;
        }
        w.flush()
    }

    /// Summary statistics printed at end of training.
    pub fn summary(&self) {
        if self.entries.is_empty() {
            return;
        }
        let first = &self.entries[0];
        let last = &self.entries[self.entries.len() - 1];
        let min_loss = self
            .entries
            .iter()
            .map(|e| e.train_loss)
            .fold(f64::INFINITY, f64::min);

        println!("\n── training summary ──");
        println!("  steps:          {} → {}", first.step, last.step);
        println!("  initial loss:   {:.4}", first.train_loss);
        println!("  final loss:     {:.4}", last.train_loss);
        println!("  best loss:      {:.4}", min_loss);
        println!("  smoothed loss:  {:.4}", self.ema_loss);

        if let Some(best_val) = self
            .entries
            .iter()
            .filter_map(|e| e.val_loss)
            .reduce(f64::min)
        {
            println!("  best val loss:  {:.4}", best_val);
        }
    }
}
