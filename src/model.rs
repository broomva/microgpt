use crate::rng::Rng;
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Per-layer weights
// ---------------------------------------------------------------------------

pub struct LayerWeights {
    pub attn_wq: Tensor,
    pub attn_wk: Tensor,
    pub attn_wv: Tensor,
    pub attn_wo: Tensor,
    pub mlp_fc1: Tensor,
    pub mlp_fc2: Tensor,
}

// ---------------------------------------------------------------------------
// Full model: embeddings + transformer layers + lm_head
// ---------------------------------------------------------------------------

pub struct Gpt {
    pub wte: Tensor,
    pub wpe: Tensor,
    pub lm_head: Tensor,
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

        let make_tensor = |rows: usize, cols: usize, rng: &mut Rng| -> Tensor {
            let data: Vec<f32> = (0..rows * cols)
                .map(|_| rng.gauss(0.0, init_std) as f32)
                .collect();
            Tensor::new(data, vec![rows, cols]).requires_grad(true)
        };

        let wte = make_tensor(vocab_size, n_embd, rng);
        let wpe = make_tensor(block_size, n_embd, rng);
        let lm_head = make_tensor(n_embd, vocab_size, rng);

        let layers = (0..n_layer)
            .map(|_| LayerWeights {
                attn_wq: make_tensor(n_embd, n_embd, rng),
                attn_wk: make_tensor(n_embd, n_embd, rng),
                attn_wv: make_tensor(n_embd, n_embd, rng),
                attn_wo: make_tensor(n_embd, n_embd, rng),
                // Weight shapes (n_in, n_out)
                mlp_fc1: make_tensor(n_embd, 4 * n_embd, rng),
                mlp_fc2: make_tensor(4 * n_embd, n_embd, rng),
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

    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.data().len()).sum()
    }

    /// Collect all parameters into a flat list.
    pub fn params(&self) -> Vec<Tensor> {
        let mut out = Vec::new();
        out.push(self.wte.clone());
        out.push(self.wpe.clone());
        out.push(self.lm_head.clone());
        for layer in &self.layers {
            out.push(layer.attn_wq.clone());
            out.push(layer.attn_wk.clone());
            out.push(layer.attn_wv.clone());
            out.push(layer.attn_wo.clone());
            out.push(layer.mlp_fc1.clone());
            out.push(layer.mlp_fc2.clone());
        }
        out
    }

    /// Dump parameter values as f32 (for saving checkpoints).
    pub fn dump_params(&self) -> Vec<f32> {
        self.params()
            .iter()
            .flat_map(|p| p.data().iter().cloned().collect::<Vec<f32>>())
            .collect()
    }

    /// Load parameter values from a flat f32 array.
    pub fn load_params(&self, data: &[f32]) {
        let mut offset = 0;
        for p in self.params() {
            let mut p_data = p.inner.borrow_mut();
            let len = p_data.data.len();
            assert!(offset + len <= data.len(), "Not enough data in checkpoint");

            for (i, &val) in p_data
                .data
                .iter_mut()
                .zip(data[offset..offset + len].iter())
            {
                *i = val;
            }
            offset += len;
        }
        assert_eq!(offset, data.len(), "Data length mismatch");
    }

    pub fn empty_kv_cache(&self) -> (Vec<Option<Tensor>>, Vec<Option<Tensor>>) {
        let k = (0..self.layers.len()).map(|_| None).collect();
        let v = (0..self.layers.len()).map(|_| None).collect();
        (k, v)
    }

    /// Forward pass
    pub fn forward(
        &self,
        token_id: usize,
        pos_id: usize,
        keys: &mut [Option<Tensor>],
        values: &mut [Option<Tensor>],
    ) -> Tensor {
        // Embeddings
        let tok_emb = self.wte.select_row(token_id); // [n_embd]
        let pos_emb = self.wpe.select_row(pos_id); // [n_embd]
        let mut x = tok_emb.add(&pos_emb);

        // Linear helper: reshape 1D->2D, matmul, reshape 2D->1D
        let linear = |input: &Tensor, w: &Tensor| -> Tensor {
            let n_in = input.shape()[0];
            let n_out = w.shape()[1];
            // x: [In]. w: [In, Out].
            let input_2d = input.reshape(vec![1, n_in]);
            let out_2d = input_2d.matmul(w);
            out_2d.reshape(vec![n_out])
        };

        for (li, layer) in self.layers.iter().enumerate() {
            // ── Multi-head attention ──
            let x_residual = x.clone();

            x = x.rmsnorm();

            let q = linear(&x, &layer.attn_wq); // [n_embd]
            let k_new = linear(&x, &layer.attn_wk); // [n_embd]
            let v_new = linear(&x, &layer.attn_wv); // [n_embd]

            // Reshape k, v to [1, n_embd] for concat
            let k_row = k_new.reshape(vec![1, self.n_head * self.head_dim]);
            let v_row = v_new.reshape(vec![1, self.n_head * self.head_dim]);

            // Update KV cache
            let k_cache = match &keys[li] {
                Some(prev) => Tensor::cat(&[prev, &k_row]),
                None => k_row.clone(),
            };
            let v_cache = match &values[li] {
                Some(prev) => Tensor::cat(&[prev, &v_row]),
                None => v_row.clone(),
            };

            keys[li] = Some(k_cache.clone());
            values[li] = Some(v_cache.clone());

            // Attention implementation
            let scale_inv = 1.0 / (self.head_dim as f32).sqrt();
            let mut head_outputs = Vec::new();

            for h in 0..self.n_head {
                // Get q_h: [D]
                // We reshape q to [H, D] then select row h
                let q_mat = q.reshape(vec![self.n_head, self.head_dim]);
                let q_h = q_mat.select_row(h);

                // Get k_cache columns for head h: [T, D]
                // k_cache is [T, C]. C = H * D.
                // We need to slice columns h*D..(h+1)*D.
                // We lack slice_col.
                // Workaround:
                // For each t, k_cache[t] -> reshape [H, D] -> select_row h -> vec of D-vecs -> cat -> [T, D].

                let timesteps = k_cache.shape()[0];

                // Calculate scores: (Q_h . K_t_h) * scale
                let mut scores = Vec::new();
                for t in 0..timesteps {
                    // Extract k_t_h from k_cache (row t)
                    // k_cache row t is [C]. Reshape [H, D]. select row h.
                    let k_t = k_cache.select_row(t); // [C]
                    let k_t_mat = k_t.reshape(vec![self.n_head, self.head_dim]);
                    let k_t_h = k_t_mat.select_row(h); // [D]

                    // Dot product
                    let dot = q_h
                        .reshape(vec![1, self.head_dim])
                        .matmul(&k_t_h.reshape(vec![self.head_dim, 1]))
                        .reshape(vec![1]); // Scalar tensor
                    scores.push(dot);
                }

                let scores_refs: Vec<&Tensor> = scores.iter().collect();
                let scores_tensor = Tensor::cat(&scores_refs); // [T]
                let weights = scores_tensor.mul_scalar(scale_inv).softmax(); // [T]

                // Weighted sum of V: weights [T] @ V_h [T, D] -> [1, D] -> [D]
                // Construct V_h [T, D] similarly
                let mut v_h_rows = Vec::new();
                for t in 0..timesteps {
                    let v_t = v_cache.select_row(t);
                    let v_t_h = v_t.reshape(vec![self.n_head, self.head_dim]).select_row(h);
                    v_h_rows.push(v_t_h);
                }
                let v_h_refs: Vec<&Tensor> = v_h_rows.iter().collect();
                let _v_h = Tensor::cat(&v_h_refs); // [T * D] flat or [T, D] depending on cat behavior
                                                   // But `cat` concatenates dims[0]. Assuming `select_row` returns 1D [D].
                                                   // cat of 1D tensors [D] -> [T * D] 1D tensor?
                                                   // `cat` implementation: output dim 0 = sum(dims[0]). Other dims match.
                                                   // `select_row` returns [D]. (1D).
                                                   // cat returns [T*D].
                                                   // This is not [T, D].
                                                   // We need to reshape each row to [1, D] before cat to get [T, D].

                // Fix for score calc above too?
                // scores elements are [1]. cat -> [T]. Correct.

                // Fix for V_h:
                // each `v_t_h` is [D]. reshape [1, D].
                let v_h_rows_2d: Vec<Tensor> = v_h_rows
                    .iter()
                    .map(|t| t.reshape(vec![1, self.head_dim]))
                    .collect();
                let v_h_rows_2d_refs: Vec<&Tensor> = v_h_rows_2d.iter().collect();
                let v_h_matrix = Tensor::cat(&v_h_rows_2d_refs); // [T, D]

                // Weighted sum
                // weights [T]. reshape [1, T].
                // weights [1, T] @ v_h_matrix [T, D] -> [1, D] -> [D]
                let attn_out_h = weights
                    .reshape(vec![1, timesteps])
                    .matmul(&v_h_matrix)
                    .reshape(vec![self.head_dim]);
                head_outputs.push(attn_out_h);
            }

            // Concat heads back to [C]
            let head_outputs_refs: Vec<&Tensor> = head_outputs.iter().collect();
            // Each head output is [D]. cat -> [H*D] -> [C].
            let x_attn = Tensor::cat(&head_outputs_refs);

            // Projection
            let x_proj = linear(&x_attn, &layer.attn_wo);
            x = x_proj.add(&x_residual);

            // ── MLP block ──
            let x_residual = x.clone();
            x = x.rmsnorm();
            x = linear(&x, &layer.mlp_fc1);
            x = x.relu();
            x = linear(&x, &layer.mlp_fc2);
            x = x.add(&x_residual);
        }

        linear(&x.rmsnorm(), &self.lm_head)
    }
}
