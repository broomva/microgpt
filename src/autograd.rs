use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Core Value type
// ---------------------------------------------------------------------------

struct ValueInner {
    data: f64,
    grad: f64,
    children: Vec<Value>,
    local_grads: Vec<f64>,
}

/// A scalar node in the computation graph.
/// Tracks its value, gradient, and how it was produced for backpropagation.
#[derive(Clone)]
pub struct Value(Rc<RefCell<ValueInner>>);

impl Value {
    /// Create a leaf node (no parents in the graph)
    pub fn new(data: f64) -> Self {
        Self(Rc::new(RefCell::new(ValueInner {
            data,
            grad: 0.0,
            children: Vec::new(),
            local_grads: Vec::new(),
        })))
    }

    /// Create a derived node with known children and local gradients
    fn derived(data: f64, children: Vec<Value>, local_grads: Vec<f64>) -> Self {
        Self(Rc::new(RefCell::new(ValueInner {
            data,
            grad: 0.0,
            children,
            local_grads,
        })))
    }

    pub fn data(&self) -> f64 {
        self.0.borrow().data
    }

    pub fn set_data(&self, val: f64) {
        self.0.borrow_mut().data = val;
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn set_grad(&self, val: f64) {
        self.0.borrow_mut().grad = val;
    }

    /// Unique identity for deduplication in the topo sort
    fn ptr_id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    // ── Unary operations ─────────────────────────────────────────────────

    pub fn powf(&self, n: f64) -> Value {
        let d = self.data();
        Value::derived(d.powf(n), vec![self.clone()], vec![n * d.powf(n - 1.0)])
    }

    pub fn log(&self) -> Value {
        let d = self.data();
        Value::derived(d.ln(), vec![self.clone()], vec![1.0 / d])
    }

    pub fn exp(&self) -> Value {
        let d = self.data();
        let e = d.exp();
        Value::derived(e, vec![self.clone()], vec![e])
    }

    pub fn relu(&self) -> Value {
        let d = self.data();
        Value::derived(
            d.max(0.0),
            vec![self.clone()],
            vec![if d > 0.0 { 1.0 } else { 0.0 }],
        )
    }

    // ── Backpropagation ──────────────────────────────────────────────────

    /// Compute gradients for all nodes in the graph via reverse-mode autodiff.
    pub fn backward(&self) {
        let mut topo: Vec<Value> = Vec::new();
        let mut visited = HashSet::new();

        fn build_topo(v: &Value, visited: &mut HashSet<usize>, topo: &mut Vec<Value>) {
            let id = v.ptr_id();
            if visited.contains(&id) {
                return;
            }
            visited.insert(id);
            let children: Vec<Value> = v.0.borrow().children.clone();
            for child in &children {
                build_topo(child, visited, topo);
            }
            topo.push(v.clone());
        }

        build_topo(self, &mut visited, &mut topo);
        self.set_grad(1.0);

        for v in topo.iter().rev() {
            let inner = v.0.borrow();
            let v_grad = inner.grad;
            let pairs: Vec<(Value, f64)> = inner
                .children
                .iter()
                .zip(inner.local_grads.iter())
                .map(|(c, &lg)| (c.clone(), lg))
                .collect();
            drop(inner);
            for (child, local_grad) in pairs {
                let new_grad = child.grad() + local_grad * v_grad;
                child.set_grad(new_grad);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Operator overloading on &Value
// ---------------------------------------------------------------------------

impl std::ops::Add for &Value {
    type Output = Value;
    fn add(self, rhs: &Value) -> Value {
        Value::derived(
            self.data() + rhs.data(),
            vec![self.clone(), rhs.clone()],
            vec![1.0, 1.0],
        )
    }
}

impl std::ops::Mul for &Value {
    type Output = Value;
    fn mul(self, rhs: &Value) -> Value {
        Value::derived(
            self.data() * rhs.data(),
            vec![self.clone(), rhs.clone()],
            vec![rhs.data(), self.data()],
        )
    }
}

impl std::ops::Neg for &Value {
    type Output = Value;
    fn neg(self) -> Value {
        let neg_one = Value::new(-1.0);
        self * &neg_one
    }
}

impl std::ops::Sub for &Value {
    type Output = Value;
    fn sub(self, rhs: &Value) -> Value {
        self + &(-rhs)
    }
}

impl std::ops::Div for &Value {
    type Output = Value;
    fn div(self, rhs: &Value) -> Value {
        self * &rhs.powf(-1.0)
    }
}

// ---------------------------------------------------------------------------
// Scalar helpers (wraps f64 into a Value node)
// ---------------------------------------------------------------------------

/// Multiply a Value by an f64 scalar
pub fn vmul(v: &Value, s: f64) -> Value {
    let sv = Value::new(s);
    v * &sv
}

/// Add an f64 scalar to a Value
pub fn vadd(v: &Value, s: f64) -> Value {
    let sv = Value::new(s);
    v + &sv
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_mul_backward() {
        let a = Value::new(2.0);
        let b = Value::new(3.0);
        let c = &a * &b; // c = 6
        let loss = &c + &a; // L = 8
        loss.backward();
        assert!((a.grad() - 4.0).abs() < 1e-9); // dL/da = b + 1 = 4
        assert!((b.grad() - 2.0).abs() < 1e-9); // dL/db = a = 2
    }

    #[test]
    fn test_relu() {
        let a = Value::new(-3.0);
        let b = a.relu();
        assert_eq!(b.data(), 0.0);

        let c = Value::new(5.0);
        let d = c.relu();
        assert_eq!(d.data(), 5.0);
    }

    #[test]
    fn test_exp_log_roundtrip() {
        let a = Value::new(2.0);
        let b = a.exp().log();
        assert!((b.data() - 2.0).abs() < 1e-9);
    }
}
