use std::rc::Rc;
use super::{Tensor, Context};

impl Tensor {
    // -----------------------------------------------------------------------
    // Element-wise Add
    // -----------------------------------------------------------------------
    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape(), other.shape(), "Shapes must match for add (no broadcasting yet)");
        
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
            backward_op
        )
    }

    // -----------------------------------------------------------------------
    // Element-wise Mul
    // -----------------------------------------------------------------------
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
                for (sg, (og, b_val)) in self_grad.iter_mut().zip(out_grad.iter().zip(b_data.iter())) {
                    *sg += *og * *b_val;
                }
            }
            
            if other_clone.inner.borrow().requires_grad {
                let mut other_grad = other_clone.grad_mut();
                for (tgt, (og, a_val)) in other_grad.iter_mut().zip(out_grad.iter().zip(a_data.iter())) {
                    *tgt += *og * *a_val;
                }
            }
        };

        Tensor::from_op(
            out_data,
            self.shape(),
            vec![self.clone(), other.clone()],
            backward_op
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
        assert_eq!(k, k2, "MatMul dimension mismatch: {:?} vs {:?}", s_shape, o_shape);
        
        let mut out_data = vec![0.0; m * n];
        let a = self.data();
        let b = other.data();
        
        // Naive O(M*N*K) loop
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                out_data[i * n + j] = sum;
            }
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
            backward_op
        )
    }

    // -----------------------------------------------------------------------
    // ReLU
    // -----------------------------------------------------------------------
    pub fn relu(&self) -> Tensor {
        let data = self.data();
        let out_data: Vec<f32> = data.iter().map(|&x| if x > 0.0 { x } else { 0.0 }).collect();
        
        let self_clone = self.clone();
        
        let backward_op = move |out: &Tensor| {
            if self_clone.inner.borrow().requires_grad {
                let mut self_grad = self_clone.grad_mut();
                let out_grad = out.grad();
                let self_data = self_clone.data(); // Need original data for mask? Or output?
                
                for (i, &val) in self_data.iter().enumerate() {
                    if val > 0.0 {
                        self_grad[i] += out_grad[i];
                    }
                }
            }
        };

        Tensor::from_op(
            out_data,
            self.shape(),
            vec![self.clone()],
            backward_op
        )
    }
}
