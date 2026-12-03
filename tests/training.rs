use rutorch::{nn::Linear, optim::Sgd, Error, Result, Tensor};

#[test]
fn gradients_accumulate_through_shared_nodes_and_repeated_backward() -> Result<()> {
    let x = Tensor::scalar(2.0, true);
    let square = x.mul(&x)?;
    let output = square.add(&square.mul(&x)?)?;
    assert_eq!(output.data(), &[12.0]);

    output.backward()?;
    assert_eq!(x.grad().as_deref(), Some(&[16.0][..]));
    assert!(square.grad().is_none());
    output.backward()?;
    assert_eq!(x.grad().as_deref(), Some(&[32.0][..]));

    x.zero_grad();
    assert!(x.grad().is_none());
    assert!(x.detach().backward().is_err());
    Ok(())
}

#[test]
fn broadcasting_reduces_gradients_across_multiple_axes() -> Result<()> {
    let left = Tensor::new(vec![2.0, 3.0], &[2, 1, 1], true)?;
    let right = Tensor::new(vec![1.0, 2.0, 3.0], &[3], true)?;
    let output = left.mul(&right)?;
    assert_eq!(output.shape(), &[2, 1, 3]);
    assert_eq!(output.data(), &[2.0, 4.0, 6.0, 3.0, 6.0, 9.0]);

    assert_eq!(
        output.backward(),
        Err(Error::Length {
            expected: 6,
            actual: 1
        })
    );
    output.backward_with(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert_eq!(left.grad().as_deref(), Some(&[14.0, 32.0][..]));
    assert_eq!(right.grad().as_deref(), Some(&[14.0, 19.0, 24.0][..]));
    Ok(())
}

#[test]
fn empty_dimensions_work_in_broadcasting_and_matmul() -> Result<()> {
    let left = Tensor::new(vec![], &[2, 0], true)?;
    let bias = Tensor::scalar(1.0, true);
    let added = left.add(&bias)?;
    assert_eq!(added.shape(), &[2, 0]);
    assert!(added.mean().data()[0].is_nan());
    added.sum().backward()?;
    assert_eq!(bias.grad().as_deref(), Some(&[0.0][..]));
    let right = Tensor::new(vec![], &[0, 3], true)?;
    let product = left.matmul(&right)?;
    assert_eq!(product.shape(), &[2, 3]);
    assert_eq!(product.data(), &[0.0; 6]);
    product.sum().backward()?;
    assert_eq!(left.grad().as_deref(), Some(&[][..]));
    assert_eq!(right.grad().as_deref(), Some(&[][..]));
    Ok(())
}

#[test]
fn linear_supports_unbatched_and_multiple_batch_dimensions() -> Result<()> {
    let layer = Linear::new(2, 1, vec![2.0, 3.0], None)?;
    let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[1, 2, 2], true)?;
    let output = layer.forward(&input)?;
    assert_eq!(output.shape(), &[1, 2, 1]);
    assert_eq!(output.data(), &[8.0, 18.0]);
    output.sum().backward()?;
    assert_eq!(input.grad().as_deref(), Some(&[2.0, 3.0, 2.0, 3.0][..]));
    assert_eq!(layer.weight().grad().as_deref(), Some(&[4.0, 6.0][..]));
    assert_eq!(
        layer
            .forward(&Tensor::new(vec![1.0, 2.0], &[2], false)?)?
            .shape(),
        &[1]
    );
    Ok(())
}

#[test]
fn cross_entropy_handles_large_logits_and_validates_targets() -> Result<()> {
    let logits = Tensor::new(vec![10_000.0, 9_999.0, -10_000.0], &[3], true)?;
    assert!(matches!(
        logits.cross_entropy(&[3]),
        Err(Error::Target { .. })
    ));
    let loss = logits.cross_entropy(&[1])?;
    assert!((loss.data()[0] - 1.3132616).abs() < 1e-6);
    loss.backward()?;
    let grad = logits.grad().unwrap();
    assert!((grad[0] - 0.7310586).abs() < 1e-6);
    assert!((grad[1] + 0.7310586).abs() < 1e-6);
    assert_eq!(grad[2], 0.0);
    Ok(())
}

#[test]
fn sgd_validates_all_parameters_before_updating_and_preserves_graph_values() -> Result<()> {
    let mut parameter = Tensor::scalar(2.0, true);
    let mut duplicate = parameter.clone();
    let square = parameter.mul(&parameter)?;
    square.backward()?;
    let optimizer = Sgd::new(0.25)?;

    assert!(optimizer.step([&mut parameter, &mut duplicate]).is_err());
    assert_eq!(parameter.data(), &[2.0]);

    optimizer.step([&mut parameter])?;
    assert_eq!(parameter.data(), &[1.0]);
    assert_eq!(parameter.grad().as_deref(), Some(&[4.0][..]));
    square.backward()?;
    assert_eq!(duplicate.grad().as_deref(), Some(&[8.0][..]));
    assert_eq!(parameter.grad().as_deref(), Some(&[4.0][..]));
    Ok(())
}
