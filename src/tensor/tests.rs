#[cfg(test)]
mod tests {
    use crate::tensor::Tensor;

    #[test]
    fn test_add() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0], vec![3]);
        let b = Tensor::new(vec![4.0, 5.0, 6.0], vec![3]);
        let c = a.add(&b);
        assert_eq!(*c.data(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_mul_scalar() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2]);
        let b = a.mul_scalar(2.0);
        assert_eq!(*b.data(), vec![2.0, 4.0]);
    }

    #[test]
    fn test_matmul_2d() {
        // A: 2x3, B: 3x2 -> C: 2x2
        // A = [[1, 2, 3], [4, 5, 6]]
        // B = [[7, 8], [9, 1], [2, 3]]
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let b = Tensor::new(vec![7.0, 8.0, 9.0, 1.0, 2.0, 3.0], vec![3, 2]);
        let c = a.matmul(&b);

        // C[0,0] = 1*7 + 2*9 + 3*2 = 7 + 18 + 6 = 31
        // C[0,1] = 1*8 + 2*1 + 3*3 = 8 + 2 + 9 = 19
        // C[1,0] = 4*7 + 5*9 + 6*2 = 28 + 45 + 12 = 85
        // C[1,1] = 4*8 + 5*1 + 6*3 = 32 + 5 + 18 = 55

        assert_eq!(c.shape(), vec![2, 2]);
        assert_eq!(*c.data(), vec![31.0, 19.0, 85.0, 55.0]);
    }

    #[test]
    fn test_autograd_simple() {
        // y = (x + 2) * 2
        // dy/dx = 2
        let x = Tensor::new(vec![1.0], vec![1]).requires_grad(true);

        let two = Tensor::new(vec![2.0], vec![1]);
        let three = x.add(&two);
        let y = three.mul_scalar(2.0);

        y.backward();

        assert_eq!(x.grad()[0], 2.0);
    }

    #[test]
    fn test_autograd_matmul() {
        // C = A @ B
        // A = [1, 2], B = [3, 4] (interpreted as 1x2 and 2x1 for dot prod?)
        // Let's do 1x1 matmul: A=[2] (1x1), B=[3] (1x1) -> C=[6]
        let a = Tensor::new(vec![2.0], vec![1, 1]).requires_grad(true);
        let b = Tensor::new(vec![3.0], vec![1, 1]).requires_grad(true);

        let c = a.matmul(&b); // 2*3 = 6

        c.backward();

        // dC/dA = B = 3
        // dC/dB = A = 2
        assert_eq!(a.grad()[0], 3.0);
        assert_eq!(b.grad()[0], 2.0);
    }

    #[test]
    fn test_relu() {
        let a = Tensor::new(vec![-1.0, 2.0], vec![2]).requires_grad(true);
        let b = a.relu();
        assert_eq!(*b.data(), vec![0.0, 2.0]);

        // Backprop of sum(relu(a))
        // d(relu)/dx = 1 if x>0, else 0
        let loss = b.mul_scalar(1.0); // essentially sum if we had sum op, but here 1-to-1
        loss.backward();

        assert_eq!(a.grad()[0], 0.0);
        assert_eq!(a.grad()[1], 1.0);
    }
}
