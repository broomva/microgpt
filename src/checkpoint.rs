use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Magic bytes to identify a microgpt checkpoint file.
const MAGIC: &[u8; 8] = b"UGPT_CKP";
/// Checkpoint format version.
const VERSION: u32 = 1;

/// Everything needed to resume training exactly where it left off.
pub struct Checkpoint {
    // ── Training progress ──
    pub step: usize,
    pub total_steps: usize,
    pub seed: u64,

    // ── RNG state (for exact replay) ──
    pub rng_state: u64,

    // ── Model architecture metadata ──
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub block_size: usize,
    pub vocab_size: usize,

    // ── Model parameters ──
    pub params: Vec<f64>,

    // ── Optimizer state ──
    pub adam_m: Vec<f64>,
    pub adam_v: Vec<f64>,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,

    // ── Best validation loss for early stopping ──
    pub best_val_loss: f64,
    pub patience_counter: usize,
}

impl Checkpoint {
    /// Save checkpoint to a binary file.
    ///
    /// Format: MAGIC(8) | VERSION(4) | metadata fields | param_count(8) |
    ///         params(f64×N) | adam_m(f64×N) | adam_v(f64×N)
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        // Write to a temp file, then rename for atomicity
        let tmp_path = path.with_extension("tmp");
        let file = fs::File::create(&tmp_path)?;
        let mut w = BufWriter::new(file);

        // Header
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;

        // Metadata
        write_u64(&mut w, self.step as u64)?;
        write_u64(&mut w, self.total_steps as u64)?;
        write_u64(&mut w, self.seed)?;
        write_u64(&mut w, self.rng_state)?;
        write_u64(&mut w, self.n_embd as u64)?;
        write_u64(&mut w, self.n_head as u64)?;
        write_u64(&mut w, self.n_layer as u64)?;
        write_u64(&mut w, self.block_size as u64)?;
        write_u64(&mut w, self.vocab_size as u64)?;
        write_f64(&mut w, self.lr)?;
        write_f64(&mut w, self.beta1)?;
        write_f64(&mut w, self.beta2)?;
        write_f64(&mut w, self.best_val_loss)?;
        write_u64(&mut w, self.patience_counter as u64)?;

        // Parameters and optimizer buffers
        let n = self.params.len();
        write_u64(&mut w, n as u64)?;
        write_f64_vec(&mut w, &self.params)?;
        write_f64_vec(&mut w, &self.adam_m)?;
        write_f64_vec(&mut w, &self.adam_v)?;

        w.flush()?;
        drop(w);

        // Atomic rename
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Load a checkpoint from a binary file.
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = fs::File::open(path)?;
        let mut r = BufReader::new(file);

        // Verify header
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Not a valid microgpt checkpoint file",
            ));
        }
        let version = read_u32(&mut r)?;
        if version != VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported checkpoint version: {version} (expected {VERSION})"),
            ));
        }

        // Metadata
        let step = read_u64(&mut r)? as usize;
        let total_steps = read_u64(&mut r)? as usize;
        let seed = read_u64(&mut r)?;
        let rng_state = read_u64(&mut r)?;
        let n_embd = read_u64(&mut r)? as usize;
        let n_head = read_u64(&mut r)? as usize;
        let n_layer = read_u64(&mut r)? as usize;
        let block_size = read_u64(&mut r)? as usize;
        let vocab_size = read_u64(&mut r)? as usize;
        let lr = read_f64(&mut r)?;
        let beta1 = read_f64(&mut r)?;
        let beta2 = read_f64(&mut r)?;
        let best_val_loss = read_f64(&mut r)?;
        let patience_counter = read_u64(&mut r)? as usize;

        // Parameters and optimizer buffers
        let n = read_u64(&mut r)? as usize;
        let params = read_f64_vec(&mut r, n)?;
        let adam_m = read_f64_vec(&mut r, n)?;
        let adam_v = read_f64_vec(&mut r, n)?;

        Ok(Self {
            step,
            total_steps,
            seed,
            rng_state,
            n_embd,
            n_head,
            n_layer,
            block_size,
            vocab_size,
            params,
            adam_m,
            adam_v,
            lr,
            beta1,
            beta2,
            best_val_loss,
            patience_counter,
        })
    }

    /// Pretty-print checkpoint metadata (for the `inspect` command).
    pub fn describe(&self) {
        println!("── microgpt checkpoint ──");
        println!("  step:           {} / {}", self.step, self.total_steps);
        println!("  seed:           {}", self.seed);
        println!("  rng_state:      {:#018x}", self.rng_state);
        println!(
            "  architecture:   embd={}, heads={}, layers={}, ctx={}",
            self.n_embd, self.n_head, self.n_layer, self.block_size
        );
        println!("  vocab_size:     {}", self.vocab_size);
        println!("  num_params:     {}", self.params.len());
        println!("  lr:             {}", self.lr);
        println!("  beta1/beta2:    {} / {}", self.beta1, self.beta2);
        println!("  best_val_loss:  {:.4}", self.best_val_loss);
        println!("  patience_ctr:   {}", self.patience_counter);

        // Quick param stats
        let mean: f64 = self.params.iter().sum::<f64>() / self.params.len() as f64;
        let var: f64 =
            self.params.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / self.params.len() as f64;
        let min = self.params.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = self
            .params
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        println!(
            "  param stats:    mean={mean:.6}, std={:.6}, min={min:.6}, max={max:.6}",
            var.sqrt()
        );
    }
}

// ---------------------------------------------------------------------------
// Checkpoint management: rotation and cleanup
// ---------------------------------------------------------------------------

/// Build the checkpoint path for a given step inside `run_dir`.
pub fn checkpoint_path(run_dir: &str, step: usize) -> PathBuf {
    Path::new(run_dir).join(format!("ckpt_step_{step:06}.bin"))
}

/// Remove old checkpoints, keeping only the latest `keep` files.
/// Always preserves `best.bin` if present.
pub fn rotate_checkpoints(run_dir: &str, keep: usize) {
    if keep == 0 {
        return; // keep all
    }
    let dir = Path::new(run_dir);
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    let mut ckpts: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("ckpt_step_") && n.ends_with(".bin"))
                .unwrap_or(false)
        })
        .collect();

    ckpts.sort(); // lexicographic = chronological due to zero-padded names

    while ckpts.len() > keep {
        if let Some(oldest) = ckpts.first() {
            let _ = fs::remove_file(oldest);
        }
        ckpts.remove(0);
    }
}

/// Save a "best" checkpoint (symlink or copy).
pub fn save_best(run_dir: &str, step: usize) {
    let src = checkpoint_path(run_dir, step);
    let dst = Path::new(run_dir).join("best.bin");
    let _ = fs::copy(&src, &dst);
}

// ---------------------------------------------------------------------------
// Binary I/O helpers
// ---------------------------------------------------------------------------

fn write_u64(w: &mut impl Write, val: u64) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn write_f64(w: &mut impl Write, val: f64) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn write_f64_vec(w: &mut impl Write, data: &[f64]) -> io::Result<()> {
    for &val in data {
        w.write_all(&val.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn read_f64_vec(r: &mut impl Read, n: usize) -> io::Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_f64(r)?);
    }
    Ok(out)
}
