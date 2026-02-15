use crate::autograd::{vadd, vmul, Value};
use crate::rng::Rng;

/// A 2D weight matrix: rows × cols of autograd Values.
pub type Matrix = Vec<Vec<Value>>;

/// KV cache: `[layer][time_step][embedding_dim]`
pub type KvCache = Vec<Vec<Vec<Value>>>;

// ---------------------------------------------------------------------------
// Neural-net primitives
// ---------------------------------------------------------------------------

/// Matrix-vector multiply: `w[nout × nin] @ x[nin] -> out[nout]`
pub fn linear(x: &[Value], w: &Matrix) -> Vec<Value> {
    w.iter()
        .map(|row| {
            let mut acc = Value::new(0.0);
            for (wi, xi) in row.iter().zip(x.iter()) {
                acc = &acc + &(wi * xi);
            }
            acc
        })
        .collect()
}

/// Convert raw logits to a probability distribution.
pub fn softmax(logits: &[Value]) -> Vec<Value> {
    let max_val = logits
        .iter()
        .map(|v| v.data())
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<Value> = logits
        .iter()
        .map(|v| (v - &Value::new(max_val)).exp())
        .collect();
    let total = exps.iter().fold(Value::new(0.0), |acc, e| &acc + e);
    exps.iter().map(|e| e / &total).collect()
}

/// Root Mean Square Normalization — stabilizes activations.
pub fn rmsnorm(x: &[Value]) -> Vec<Value> {
    let n = x.len() as f64;
    let ms = x.iter().fold(Value::new(0.0), |acc, xi| &acc + &(xi * xi));
    let ms = vmul(&ms, 1.0 / n);
    let scale = vadd(&ms, 1e-5).powf(-0.5);
    x.iter().map(|xi| xi * &scale).collect()
}

// ---------------------------------------------------------------------------
// Per-layer weights
// ---------------------------------------------------------------------------

pub struct LayerWeights {
    pub attn_wq: Matrix,
    pub attn_wk: Matrix,
    pub attn_wv: Matrix,
    pub attn_wo: Matrix,
    pub mlp_fc1: Matrix,
    pub mlp_fc2: Matrix,
}

// ---------------------------------------------------------------------------
// Full model: embeddings + transformer layers + lm_head
// ---------------------------------------------------------------------------

pub struct Gpt {
    pub wte: Matrix,
    pub wpe: Matrix,
    pub lm_head: Matrix,
    pub layers: Vec<LayerWeights>,
    pub n_head: usize,
    pub head_dim: usize,
}

impl Gpt {
    /// Initialize all parameters with small Gaussian noise.
    pub fn new(
        vocab_size: usize,
        n_embd: usize,
        n_head: usize,
        n_layer: usize,
        block_size: usize,
        init_std: f64,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = n_embd / n_head;

        let mat = |nout: usize, nin: usize| -> Matrix {
            (0..nout)
                .map(|_| {
                    (0..nin)
                        .map(|_| Value::new(rng.gauss(0.0, init_std)))
                        .collect()
                })
                .collect()
        };

        let wte = mat(vocab_size, n_embd);
        let wpe = mat(block_size, n_embd);
        let lm_head = mat(vocab_size, n_embd);

        let layers = (0..n_layer)
            .map(|_| LayerWeights {
                attn_wq: mat(n_embd, n_embd),
                attn_wk: mat(n_embd, n_embd),
                attn_wv: mat(n_embd, n_embd),
                attn_wo: mat(n_embd, n_embd),
                mlp_fc1: mat(4 * n_embd, n_embd),
                mlp_fc2: mat(n_embd, 4 * n_embd),
            })
            .collect();

        Self {
            wte,
            wpe,
            lm_head,
            layers,
            n_head,
            head_dim,
        }
    }

    /// Collect all parameters into a flat list (consistent ordering).
    pub fn params(&self) -> Vec<Value> {
        let mut out = Vec::new();
        let push_mat = |mat: &Matrix, out: &mut Vec<Value>| {
            for row in mat {
                for p in row {
                    out.push(p.clone());
                }
            }
        };
        push_mat(&self.wte, &mut out);
        push_mat(&self.wpe, &mut out);
        push_mat(&self.lm_head, &mut out);
        for layer in &self.layers {
            push_mat(&layer.attn_wq, &mut out);
            push_mat(&layer.attn_wk, &mut out);
            push_mat(&layer.attn_wv, &mut out);
            push_mat(&layer.attn_wo, &mut out);
            push_mat(&layer.mlp_fc1, &mut out);
            push_mat(&layer.mlp_fc2, &mut out);
        }
        out
    }

    /// Dump parameter values as f64 (for saving checkpoints).
    pub fn dump_params(&self) -> Vec<f64> {
        self.params().iter().map(|p| p.data()).collect()
    }

    /// Load parameter values from a flat f64 array (from a checkpoint).
    /// Panics if the array length doesn't match the model.
    pub fn load_params(&self, data: &[f64]) {
        let params = self.params();
        assert_eq!(
            params.len(),
            data.len(),
            "Checkpoint has {} params but model expects {}",
            data.len(),
            params.len()
        );
        for (p, &val) in params.iter().zip(data.iter()) {
            p.set_data(val);
        }
    }

    /// Create a fresh KV cache (empty at each layer).
    pub fn empty_kv_cache(&self) -> (KvCache, KvCache) {
        let k: KvCache = (0..self.layers.len()).map(|_| Vec::new()).collect();
        let v: KvCache = (0..self.layers.len()).map(|_| Vec::new()).collect();
        (k, v)
    }

    /// Forward pass: single token at a position -> logits over vocab.
    pub fn forward(
        &self,
        token_id: usize,
        pos_id: usize,
        keys: &mut KvCache,
        values: &mut KvCache,
    ) -> Vec<Value> {
        let tok_emb = &self.wte[token_id];
        let pos_emb = &self.wpe[pos_id];
        let mut x: Vec<Value> = tok_emb
            .iter()
            .zip(pos_emb.iter())
            .map(|(t, p)| t + p)
            .collect();
        x = rmsnorm(&x);

        for (li, layer) in self.layers.iter().enumerate() {
            // ── Multi-head attention ──
            let x_residual = x.clone();
            x = rmsnorm(&x);
            let q = linear(&x, &layer.attn_wq);
            let k = linear(&x, &layer.attn_wk);
            let v = linear(&x, &layer.attn_wv);
            keys[li].push(k);
            values[li].push(v);

            let mut x_attn: Vec<Value> = Vec::with_capacity(self.n_head * self.head_dim);
            let scale = (self.head_dim as f64).sqrt();

            for h in 0..self.n_head {
                let hs = h * self.head_dim;
                let q_h = &q[hs..hs + self.head_dim];
                let num_cached = keys[li].len();

                let attn_logits: Vec<Value> = (0..num_cached)
                    .map(|t| {
                        let mut dot = Value::new(0.0);
                        for j in 0..self.head_dim {
                            dot = &dot + &(&q_h[j] * &keys[li][t][hs + j]);
                        }
                        vmul(&dot, 1.0 / scale)
                    })
                    .collect();

                let attn_weights = softmax(&attn_logits);

                for j in 0..self.head_dim {
                    let mut out = Value::new(0.0);
                    for t in 0..num_cached {
                        out = &out + &(&attn_weights[t] * &values[li][t][hs + j]);
                    }
                    x_attn.push(out);
                }
            }

            x = linear(&x_attn, &layer.attn_wo);
            x = x
                .iter()
                .zip(x_residual.iter())
                .map(|(a, b)| a + b)
                .collect();

            // ── MLP block ──
            let x_residual = x.clone();
            x = rmsnorm(&x);
            x = linear(&x, &layer.mlp_fc1);
            x = x.iter().map(|xi| xi.relu()).collect();
            x = linear(&x, &layer.mlp_fc2);
            x = x
                .iter()
                .zip(x_residual.iter())
                .map(|(a, b)| a + b)
                .collect();
        }

        linear(&x, &self.lm_head)
    }
}
