use super::Tensor;

impl Tensor {
    #[allow(dead_code)]
    // -----------------------------------------------------------------------
    // Element-wise Add
    // -----------------------------------------------------------------------
    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape(),
            other.shape(),
            "Shapes must match for add (no broadcasting yet)"
        );

        let a = self.data();
        let b = other.data();
        let mut out_data = Vec::with_capacity(a.len());
        for (x, y) in a.iter().zip(b.iter()) {
            out_data.push(x + y);
        }

        // Backward closure
        let self_clone = self.clone();
        let other_clone = other.clone();
        let backward_op = move |out: &Tensor| {
            let out_grad = out.grad();

            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                for (sg, og) in self_grad.iter_mut().zip(out_grad.iter()) {
                    *sg += *og;
                }
            }

            if other_clone.inner.borrow().requires_grad {
                let mut other_grad = other_clone.grad_mut();
                for (og_tgt, og_src) in other_grad.iter_mut().zip(out_grad.iter()) {
                    *og_tgt += *og_src;
                }
            }
        };

        Tensor::from_op(
            out_data,
            self.shape(),
            vec![self.clone(), other.clone()],
            backward_op,
        )
    }

    // -----------------------------------------------------------------------
    // Element-wise Mul
    // -----------------------------------------------------------------------
    #[allow(dead_code)]
    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "Shapes must match for mul");

        let a = self.data();
        let b = other.data();
        let mut out_data = Vec::with_capacity(a.len());
        for (x, y) in a.iter().zip(b.iter()) {
            out_data.push(x * y);
        }

        let self_clone = self.clone();
        let other_clone = other.clone();

        let backward_op = move |out: &Tensor| {
            let out_grad = out.grad();
            let a_data = self_clone.data();
            let b_data = other_clone.data();

            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                for (sg, (og, b_val)) in
                    self_grad.iter_mut().zip(out_grad.iter().zip(b_data.iter()))
                {
                    *sg += *og * *b_val;
                }
            }

            if other_clone.inner.borrow().requires_grad {
                let mut other_grad = other_clone.grad_mut();
                for (tgt, (og, a_val)) in other_grad
                    .iter_mut()
                    .zip(out_grad.iter().zip(a_data.iter()))
                {
                    *tgt += *og * *a_val;
                }
            }
        };

        Tensor::from_op(
            out_data,
            self.shape(),
            vec![self.clone(), other.clone()],
            backward_op,
        )
    }

    // -----------------------------------------------------------------------
    // Matrix Multiplication (2D only for now)
    // -----------------------------------------------------------------------
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let s_shape = self.shape();
        let o_shape = other.shape();

        assert_eq!(s_shape.len(), 2, "MatMul LHS must be 2D");
        assert_eq!(o_shape.len(), 2, "MatMul RHS must be 2D");
        let (m, k) = (s_shape[0], s_shape[1]);
        let (k2, n) = (o_shape[0], o_shape[1]);
        assert_eq!(
            k, k2,
            "MatMul dimension mismatch: {:?} vs {:?}",
            s_shape, o_shape
        );

        let mut out_data = vec![0.0; m * n];
        let a = self.data();
        let b = other.data();

        // Naive O(M*N*K) loop
        // Naive O(M*N*K) loop
        #[cfg(not(target_os = "macos"))]
        {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0;
                    for p in 0..k {
                        sum += a[i * k + p] * b[p * n + j];
                    }
                    out_data[i * n + j] = sum;
                }
            }
        }

        #[cfg(target_os = "macos")]
        unsafe {
            use cblas_sys::{cblas_sgemm, CblasNoTrans, CblasRowMajor};
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                out_data.as_mut_ptr(),
                n as i32,
            );
        }

        let self_clone = self.clone();
        let other_clone = other.clone();

        let backward_op = move |out: &Tensor| {
            let out_grad = out.grad();

            // dA = dC @ B^T
            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                let b_data = other_clone.data();

                // (M, N) @ (N, K)^T -> (M, K)
                // b is (K, N), so B^T is (N, K)
                // Actually input b was (K, N).
                // Let's verify shapes:
                // A: (M, K), B: (K, N), C: (M, N)
                // dA: (M, K) = dC (M, N) @ B^T (N, K)

                for i in 0..m {
                    for p in 0..k {
                        let mut sum = 0.0;
                        for j in 0..n {
                            sum += out_grad[i * n + j] * b_data[p * n + j];
                        }
                        self_grad[i * k + p] += sum;
                    }
                }
            }

            // dB = A^T @ dC
            if other_clone.inner.borrow().requires_grad {
                let mut other_grad = other_clone.grad_mut();
                let a_data = self_clone.data();

                // (M, K)^T @ (M, N) -> (K, N)
                for p in 0..k {
                    for j in 0..n {
                        let mut sum = 0.0;
                        for i in 0..m {
                            sum += a_data[i * k + p] * out_grad[i * n + j];
                        }
                        other_grad[p * n + j] += sum;
                    }
                }
            }
        };

        Tensor::from_op(
            out_data,
            vec![m, n],
            vec![self.clone(), other.clone()],
            backward_op,
        )
    }

    // -----------------------------------------------------------------------
    // ReLU
    // -----------------------------------------------------------------------
    pub fn relu(&self) -> Tensor {
        let data = self.data();
        let out_data: Vec<f32> = data
            .iter()
            .map(|&x| if x > 0.0 { x } else { 0.0 })
            .collect();

        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            let req_grad = self_clone.inner.borrow().requires_grad;
            if req_grad {
                // 1. Calculate updates using immutable borrows
                let out_grad = out.grad();
                let self_data = self_clone.data();
                let mut updates = Vec::with_capacity(out_grad.len());

                for (i, &val) in self_data.iter().enumerate() {
                    if val > 0.0 {
                        updates.push((i, out_grad[i]));
                    }
                }

                // Drop immutable borrows
                drop(out_grad);
                drop(self_data);

                // 2. Apply updates with mutable borrow
                let mut self_grad = self_clone.grad_mut();
                for (i, val) in updates {
                    self_grad[i] += val;
                }
            }
        };

        Tensor::from_op(out_data, self.shape(), vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Exp
    // -----------------------------------------------------------------------
    #[allow(dead_code)]
    pub fn exp(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.exp()).collect();
        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            let req_grad = self_clone.inner.borrow().requires_grad;
            if req_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();
                // d/dx(exp(x)) = exp(x) = out
                let out_data = out.data();
                for (sg, (og, oval)) in self_grad
                    .iter_mut()
                    .zip(out_grad.iter().zip(out_data.iter()))
                {
                    *sg += *og * *oval;
                }
            }
        };

        Tensor::from_op(data, self.shape(), vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Log
    // -----------------------------------------------------------------------
    pub fn log(&self) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|x| x.ln()).collect();
        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            let req_grad = self_clone.inner.borrow().requires_grad;
            if req_grad {
                // 1. Compute
                let out_grad = out.grad();
                let in_data = self_clone.data();
                let mut updates = Vec::with_capacity(in_data.len());

                for (og, ival) in out_grad.iter().zip(in_data.iter()) {
                    updates.push(*og / *ival);
                }

                drop(out_grad);
                drop(in_data);

                // 2. Apply
                let mut self_grad = self_clone.grad_mut();
                for (i, val) in updates.iter().enumerate() {
                    self_grad[i] += val;
                }
            }
        };

        Tensor::from_op(data, self.shape(), vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Softmax
    // -----------------------------------------------------------------------
    pub fn softmax(&self) -> Tensor {
        // Assume flat reduction for now (1D) or last-dim reduction if 2D?
        // MicroGPT processes 1 token at a time so it's 1D [Vocab].
        // But Attention is [HeadDim].
        // Let's assume input is 1D or we reduce over last dim.
        // For simplicity: 1D.

        let x = self.data();
        let max_val = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let exps: Vec<f32> = x.iter().map(|&v| (v - max_val).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let out_data: Vec<f32> = exps.iter().map(|&v| v / sum).collect();
        let _n = out_data.len();

        let self_clone = self.clone();

        // We capture output to use in backward (it simplifies math: S_i)
        // Note: we can't capture `Tensor` of output because it's not created yet.
        // But we can capture the `out_data` clone or re-access output tensor in closure.
        // Accessing output tensor in closure causes borrow check issues if we are not careful?
        // Actually the `backward_op` gets `out: &Tensor` as argument! Perfect.

        let backward_op = move |out: &Tensor| {
            let req_grad = self_clone.inner.borrow().requires_grad;
            if req_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();
                let s = out.data(); // This is Softmax output S

                // dX_i = S_i * (dY_i - sum_k(dY_k * S_k))
                let mut dot = 0.0;
                for (dy, sv) in out_grad.iter().zip(s.iter()) {
                    dot += dy * sv;
                }

                let n = s.len();
                for i in 0..n {
                    self_grad[i] += s[i] * (out_grad[i] - dot);
                }
            }
        };

        Tensor::from_op(out_data, self.shape(), vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // RMSNorm
    // -----------------------------------------------------------------------
    pub fn rmsnorm(&self) -> Tensor {
        let x = self.data();
        let n = x.len() as f32;
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let rms = (ss / n + 1e-5).sqrt();
        let scale = 1.0 / rms;

        let out_data: Vec<f32> = x.iter().map(|v| v * scale).collect();

        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            let req_grad = self_clone.inner.borrow().requires_grad;
            if req_grad {
                // 1. Calculate updates using immutable borrows
                let out_grad = out.grad();
                let x_data = self_clone.data(); // Input X
                let mut updates = Vec::with_capacity(x_data.len());

                let n = x_data.len() as f32;

                // Recompute rms/scale
                let ss: f32 = x_data.iter().map(|v| v * v).sum();
                let rms = (ss / n + 1e-5).sqrt();
                let inv_rms = 1.0 / rms;

                // sum(dout * x)
                let mut dot_dout_x = 0.0;
                for (dout, val) in out_grad.iter().zip(x_data.iter()) {
                    dot_dout_x += dout * val;
                }

                // dx = 1/rms * (dout - x * (dot / (N * rms^2))) ?
                // Actually: dy/dx = (1/rms) * (I - x*x^T / (N*rms^2))
                // dout * dy/dx = 1/rms * (dout - x * (dout*x) / (N*rms^2))
                //              = inv_rms * (dout - x * dot / (n * rms * rms))

                let factor = dot_dout_x / (n * rms * rms);

                for (i, &val) in x_data.iter().enumerate() {
                    let dout = out_grad[i];
                    updates.push(inv_rms * (dout - val * factor));
                }

                // Drop immutable borrows
                drop(out_grad);
                drop(x_data);

                // 2. Apply updates
                let mut self_grad = self_clone.grad_mut();
                for (i, val) in updates.iter().enumerate() {
                    self_grad[i] += val;
                }
            }
        };

        Tensor::from_op(out_data, self.shape(), vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Cat (Concatenate) - Dim 0 only for now
    // -----------------------------------------------------------------------
    pub fn cat(tensors: &[&Tensor]) -> Tensor {
        if tensors.is_empty() {
            panic!("Cannot cat empty list");
        }
        let dims = tensors[0].shape().len();
        let common_shape = &tensors[0].shape()[1..]; // dimensions after 0

        let mut total_rows = 0;
        for t in tensors {
            assert_eq!(
                t.shape().len(),
                dims,
                "All tensors must have same number of dimensions"
            );
            assert_eq!(
                &t.shape()[1..],
                common_shape,
                "All tensors must have same shape except dim 0"
            );
            total_rows += t.shape()[0];
        }

        // Output shape
        let mut out_shape = vec![total_rows];
        out_shape.extend_from_slice(common_shape);

        // Flattened size
        let total_elements: usize = out_shape.iter().product();
        let mut out_data = Vec::with_capacity(total_elements);

        // Offset map for backward
        let mut offsets = Vec::new();
        let mut current_offset = 0;

        for t in tensors {
            let data = t.data();
            out_data.extend_from_slice(&data);
            offsets.push(current_offset);
            current_offset += data.len();
        }

        // Backward
        // We need to capture ALL inputs.
        // And we need to know where to slice the grad.
        let inputs: Vec<Tensor> = tensors.iter().map(|&t| t.clone()).collect();
        let offsets_clone = offsets.clone();
        let inputs_capture = inputs.clone();

        let backward_op = move |out: &Tensor| {
            let out_grad = out.grad();

            for (i, input) in inputs_capture.iter().enumerate() {
                if input.inner.borrow().requires_grad {
                    let mut input_grad = input.grad_mut();
                    let start = offsets_clone[i];
                    let len = input_grad.len();
                    let end = start + len;

                    let slice = &out_grad[start..end];
                    for (ig, &og) in input_grad.iter_mut().zip(slice.iter()) {
                        *ig += og;
                    }
                }
            }
        };

        Tensor::from_op(out_data, out_shape, inputs, backward_op)
    }

    // -----------------------------------------------------------------------
    // Embedding / Select Row
    // -----------------------------------------------------------------------
    pub fn select_row(&self, idx: usize) -> Tensor {
        let shape = self.shape();
        assert_eq!(shape.len(), 2, "select_row requires 2D tensor");
        let (rows, cols) = (shape[0], shape[1]);
        assert!(idx < rows, "Index out of bounds");

        let start = idx * cols;
        let end = start + cols;
        let data = self.data()[start..end].to_vec();

        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();

                // Add gradient to the selected row
                let start = idx * cols;
                for (i, &g) in out_grad.iter().enumerate() {
                    self_grad[start + i] += g;
                }
            }
        };

        Tensor::from_op(data, vec![cols], vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Reshape
    // -----------------------------------------------------------------------
    pub fn reshape(&self, shape: Vec<usize>) -> Tensor {
        let current_len: usize = self.shape().iter().product();
        let new_len: usize = shape.iter().product();
        assert_eq!(current_len, new_len, "Reshape must preserve element count");

        let data = self.data().to_vec(); // Copy for now

        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();
                // Just copy gradients back directly since data order is preserved (assuming C-contiguous)
                // If strides change significantly this might fail for general Tensor library,
                // but for Phase 1 `Vec<f32>` is always contiguous flat buffer.
                for (ig, &og) in self_grad.iter_mut().zip(out_grad.iter()) {
                    *ig += og;
                }
            }
        };

        Tensor::from_op(data, shape, vec![self.clone()], backward_op)
    }

    // -----------------------------------------------------------------------
    // Multiply by Scalar
    // -----------------------------------------------------------------------
    pub fn mul_scalar(&self, scalar: f32) -> Tensor {
        let data: Vec<f32> = self.data().iter().map(|&x| x * scalar).collect();
        let self_clone = self.clone();

        let backward_op = move |out: &Tensor| {
            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();
                for (sg, og) in self_grad.iter_mut().zip(out_grad.iter()) {
                    *sg += *og * scalar;
                }
            }
        };

        Tensor::from_op(data, self.shape(), vec![self.clone()], backward_op)
    }
}
