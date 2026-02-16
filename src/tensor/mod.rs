pub mod autograd;
pub mod ops;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Tensor structure
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Tensor {
    pub(crate) inner: Rc<RefCell<TensorInner>>,
}

pub(crate) struct TensorInner {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    #[allow(dead_code)]
    pub strides: Vec<usize>,
    pub grad: Option<Vec<f32>>,
    pub requires_grad: bool,
    pub ctx: Option<Context>, // For autograd
    pub id: usize,
}

pub(crate) struct Context {
    pub parents: Vec<Tensor>,
    pub op: Rc<dyn Fn(&Tensor)>, // The backward function: arg is the primitive output tensor (self)
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Self {
        let strides = compute_strides(&shape);
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "Data length match shape product"
        );

        static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Self {
            inner: Rc::new(RefCell::new(TensorInner {
                data,
                shape,
                strides,
                grad: None,
                requires_grad: false,
                ctx: None,
                id,
            })),
        }
    }

    pub fn requires_grad(self, req: bool) -> Self {
        self.inner.borrow_mut().requires_grad = req;
        if req && self.inner.borrow().grad.is_none() {
            let len = self.inner.borrow().data.len();
            self.inner.borrow_mut().grad = Some(vec![0.0; len]);
        }
        self
    }

    // Internal helper to create a derived tensor
    pub(crate) fn from_op(
        data: Vec<f32>,
        shape: Vec<usize>,
        parents: Vec<Tensor>,
        op: impl Fn(&Tensor) + 'static,
    ) -> Self {
        let strides = compute_strides(&shape);
        static NEXT_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        // If any parent requires grad, this tensor requires grad
        let req_grad = parents.iter().any(|p| p.inner.borrow().requires_grad);
        let grad = if req_grad {
            Some(vec![0.0; data.len()])
        } else {
            None
        };

        Self {
            inner: Rc::new(RefCell::new(TensorInner {
                data,
                shape,
                strides,
                grad,
                requires_grad: req_grad,
                ctx: if req_grad {
                    Some(Context {
                        parents,
                        op: Rc::new(op),
                    })
                } else {
                    None
                },
                id,
            })),
        }
    }

    pub fn data(&self) -> std::cell::Ref<'_, Vec<f32>> {
        std::cell::Ref::map(self.inner.borrow(), |i| &i.data)
    }

    pub fn grad(&self) -> std::cell::Ref<'_, Vec<f32>> {
        std::cell::Ref::map(self.inner.borrow(), |i| i.grad.as_ref().unwrap())
    }

    pub fn grad_mut(&self) -> std::cell::RefMut<'_, Vec<f32>> {
        std::cell::RefMut::map(self.inner.borrow_mut(), |i| i.grad.as_mut().unwrap())
    }

    pub fn shape(&self) -> Vec<usize> {
        self.inner.borrow().shape.clone()
    }

    pub fn id(&self) -> usize {
        self.inner.borrow().id
    }

    pub fn zero_grad(&self) {
        if let Some(grad) = &mut self.inner.borrow_mut().grad {
            for g in grad.iter_mut() {
                *g = 0.0;
            }
        }
    }
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return vec![];
    }
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}
