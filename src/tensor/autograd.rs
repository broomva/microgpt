use super::Tensor;
use std::collections::HashSet;

impl Tensor {
    /// Backward pass: computes gradients for all ancestors in the graph.
    pub fn backward(&self) {
        // Topological sort
        let mut topo = Vec::new();
        let mut visited = HashSet::new();

        fn build_topo(v: &Tensor, visited: &mut HashSet<usize>, topo: &mut Vec<Tensor>) {
            if visited.contains(&v.id()) {
                return;
            }
            visited.insert(v.id());
            
            // Need to handle the Option<Context> carefully to avoid long borrow
            let parents = if let Some(ctx) = &v.inner.borrow().ctx {
                 ctx.parents.clone()
            } else {
                return;
            };

            for parent in parents {
                build_topo(&parent, visited, topo);
            }
            topo.push(v.clone());
        }

        build_topo(self, &mut visited, &mut topo);
        
        // Seed output gradient with 1.0 (assuming scalar loss)
        {
            let mut grad = self.grad_mut();
            if grad.len() == 1 {
                 grad[0] = 1.0;
            } else {
                 // For non-scalar outputs (like batched loss?), usually you assume implicit sum
                 // But typically backward() is called on scalar.
                 // We will fill with 1.0s to be safe or panic? 
                 // Karpathy's code fills with 1.0.
                 for g in grad.iter_mut() { *g = 1.0; }
            }
        }

        // Reverse pass
        for v in topo.iter().rev() {
            // We need to extract the op closure without holding a borrow on v
            let op = if let Some(ctx) = &v.inner.borrow().ctx {
                ctx.op.clone()
            } else {
                continue;
            };
            
            // Execute the backward op
            (op)(v);
        }
    }
}
