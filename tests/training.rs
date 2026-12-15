use rutorch::{
    enable_grad, is_grad_enabled, nn::Linear, no_grad, optim::Sgd, Error, Result, Tensor,
};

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
fn sgd_validates_parameters_then_updates_all_aliases() -> Result<()> {
    let mut parameter = Tensor::scalar(2.0, true);
    let mut duplicate = parameter.clone();
    let square = parameter.mul(&parameter)?;
    square.backward()?;
    let optimizer = Sgd::new(0.25)?;

    assert!(optimizer.step([&mut parameter, &mut duplicate]).is_err());
    assert_eq!(parameter.data(), &[2.0]);
    assert_eq!(parameter.version(), 0);

    optimizer.step([&mut parameter])?;
    assert_eq!(parameter.data(), &[1.0]);
    assert_eq!(duplicate.data(), &[1.0]);
    assert_eq!(duplicate.version(), 1);
    assert_eq!(parameter.grad().as_deref(), Some(&[4.0][..]));
    assert_eq!(
        square.backward(),
        Err(Error::ModifiedInPlace {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(duplicate.grad().as_deref(), Some(&[4.0][..]));
    assert_eq!(parameter.grad().as_deref(), Some(&[4.0][..]));
    parameter.requires_grad_(false)?;
    optimizer.step([&mut parameter])?;
    assert_eq!(duplicate.data(), &[0.0]);
    assert_eq!(duplicate.version(), 2);
    Ok(())
}

#[test]
fn inplace_mutation_respects_grad_mode_and_detects_saved_version_changes() -> Result<()> {
    let leaf = Tensor::scalar(2.0, true);
    let untracked = Tensor::scalar(3.0, false);
    let unaffected = leaf.add(&untracked)?;
    let affected = leaf.mul(&untracked)?;
    assert!(leaf.fill_(9.0).is_err());
    assert!(untracked.copy_(&leaf).is_err());
    no_grad(|| untracked.copy_(&leaf))?;
    assert_eq!(untracked.data(), &[2.0]);
    assert_eq!(untracked.version(), 1);
    assert!(matches!(
        affected.backward(),
        Err(Error::ModifiedInPlace { .. })
    ));
    assert!(leaf.grad().is_none());
    unaffected.backward()?;
    assert_eq!(leaf.grad().as_deref(), Some(&[1.0][..]));

    leaf.zero_grad();
    let exp = leaf.exp();
    no_grad(|| leaf.fill_(0.0))?;
    exp.backward()?;
    assert_eq!(leaf.grad().as_deref(), Some(&[2.0_f32.exp()][..]));
    exp.detach().zero_()?;
    assert!(matches!(exp.backward(), Err(Error::ModifiedInPlace { .. })));
    Ok(())
}

#[test]
fn grad_mode_restores_nesting_and_preserves_view_aliases() -> Result<()> {
    let tracked = Tensor::new(vec![1., 2.], &[2], true)?;
    let view = no_grad(|| {
        assert!(!is_grad_enabled());
        assert!(!tracked.exp().requires_grad());
        assert!(Tensor::scalar(2.0, true).requires_grad());
        assert!(enable_grad(|| tracked.exp().requires_grad()));
        assert!(!is_grad_enabled());
        tracked.view(&[1, 2])
    })?;
    assert!(is_grad_enabled());
    assert!(view.requires_grad());
    assert!(view.is_leaf());
    assert!(view.shares_storage(&tracked));
    view.sum().backward()?;
    assert!(view.grad().is_none());
    assert!(tracked.grad().is_none());
    assert!(view.fill_(7.).is_err());
    no_grad(|| view.fill_(7.))?;
    assert_eq!(tracked.data(), &[7., 7.]);
    assert!(matches!(
        view.sum().backward(),
        Err(Error::ModifiedInPlace { .. })
    ));

    let _ = std::panic::catch_unwind(|| no_grad(|| panic!("restore mode on unwind")));
    assert!(is_grad_enabled());
    Ok(())
}

#[test]
fn requires_grad_flag_updates_leaf_accumulation() -> Result<()> {
    let input = Tensor::scalar(2., true);
    let saved = input.mul(&input)?;
    input.requires_grad_(false)?;
    saved.backward()?;
    assert!(input.grad().is_none());
    let previous_view = input.view(&[1])?;
    input.requires_grad_(true)?;
    assert!(previous_view.requires_grad());
    previous_view.sum().backward()?;
    assert!(input.grad().is_none());
    saved.backward()?;
    assert_eq!(input.grad().as_deref(), Some(&[4.][..]));
    assert_eq!(input.version(), 0);
    assert!(saved.requires_grad_(false).is_err());

    let detached = saved.detach();
    detached.requires_grad_(true)?;
    detached.backward()?;
    assert_eq!(detached.grad().as_deref(), Some(&[1.][..]));
    assert!(detached.shares_storage(&saved));
    Ok(())
}
