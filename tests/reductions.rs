use std::{error::Error, fs};

use rutorch::{
    checkpoint::Checkpoint, no_grad, Complex32, ComplexFloat16, DType, Device,
    Error as TensorError, Float16, Result, ScalarValue, TypedTensor,
};

#[test]
fn reductions_validate_axes_identities_and_output_dtypes() -> Result<()> {
    for device in [Device::Cpu, Device::Meta] {
        let empty = TypedTensor::empty(&[2, 0, 3], DType::F32, device, false)?;
        assert!(empty.amax(&[1], false).is_err());
        assert_eq!(empty.amax(&[0], false)?.shape(), &[0, 3]);
        assert!(empty.argmax(None, false).is_err());
        assert_eq!(empty.all_dims(Some(&[1]), true)?.shape(), &[2, 1, 3]);
        assert_eq!(empty.prod_dim(1, false, None)?.shape(), &[2, 3]);
        assert!(empty.mean_dims(Some(&[0, -3]), false, None).is_err());
        assert!(empty.sum_dim(3, false).is_err());
        let integer = TypedTensor::ones(&[3, 2], DType::I64, device, false)?;
        assert!(integer.mean().is_err());
        assert!(integer.nanmean(None, false, Some(DType::F32)).is_err());
        assert!(integer.var(None, 1.0, false).is_err());
        assert_eq!(integer.sum_to_size(&[3, 1])?.shape(), &[3, 1]);
        assert!(integer.sum_to_size(&[3, 3]).is_err());
        assert_eq!(
            integer.mean_dims(None, false, Some(DType::F64))?.dtype(),
            DType::F64
        );
        assert_eq!(integer.logsumexp(&[-1], false)?.dtype(), DType::F32);
        let scalar = TypedTensor::ones(&[], DType::F32, device, true)?;
        assert_eq!(scalar.sum_dims(Some(&[-1]), true, None)?.shape(), &[]);
        assert!(scalar.sum_dims(Some(&[-1, 0]), false, None).is_err());
    }

    let input = TypedTensor::new(vec![i64::MAX, i64::MAX, i64::MAX - 1], &[3], false)?;
    let TypedTensor::I64(index) = input.argmax(None, false)? else {
        panic!("expected I64 indices");
    };
    assert_eq!(index.data(), &[0]);
    let TypedTensor::I64(index) = input.argmin(None, false)? else {
        panic!("expected I64 indices");
    };
    assert_eq!(index.data(), &[2]);
    let TypedTensor::I64(sum) = input.sum()? else {
        panic!("expected I64 sum");
    };
    assert_eq!(sum.data(), &[i64::MAX - 3]);
    let too_large = TypedTensor::empty(&[0, isize::MAX as usize], DType::U8, Device::Cpu, false)?;
    assert!(matches!(
        too_large.sum_dim(0, false),
        Err(TensorError::ShapeOverflow)
    ));
    Ok(())
}

#[test]
fn reduction_backward_checks_only_values_it_saves() -> Result<()> {
    let input =
        |device| TypedTensor::full(&[2, 3], ScalarValue::Float(2.0), DType::F32, device, true);
    let changed = |result: &TypedTensor| {
        matches!(result.backward(), Err(TensorError::ModifiedInPlace { .. }))
    };
    for device in [Device::Cpu, Device::Meta] {
        let x = input(device)?;
        let sum = x.sum()?;
        no_grad(|| x.fill_(ScalarValue::Float(1.0)))?;
        no_grad(|| sum.zero_())?;
        sum.backward()?;

        let x = input(device)?;
        let product = x.prod(Some(DType::F64))?;
        no_grad(|| x.zero_())?;
        assert!(changed(&product));

        let x = input(device)?;
        let product = x.prod(None)?;
        no_grad(|| product.zero_())?;
        assert!(changed(&product));

        let x = input(device)?;
        let (values, indices) = x.max_dim(-1, true)?;
        let outcome = values.sum()?;
        no_grad(|| x.zero_())?;
        no_grad(|| values.zero_())?;
        outcome.backward()?;
        no_grad(|| indices.zero_())?;
        assert!(changed(&outcome));

        let x = input(device)?;
        let maximum = x.amax(&[0, 1], false)?;
        no_grad(|| maximum.zero_())?;
        assert!(changed(&maximum));

        let x = input(device)?;
        let variance = x.var(None, 1.0, false)?;
        no_grad(|| variance.zero_())?;
        variance.backward()?;
        let standard_deviation = x.std(None, 1.0, false)?;
        no_grad(|| standard_deviation.zero_())?;
        assert!(changed(&standard_deviation));

        let x = input(device)?;
        let nanmean = x.nanmean(None, false, None)?;
        no_grad(|| x.zero_())?;
        assert!(changed(&nanmean));

        let x = input(device)?;
        let (minimum, maximum) = x.aminmax(None, false)?;
        assert!(maximum.requires_grad());
        assert!(!minimum.is_leaf());
        assert!(matches!(
            maximum.backward(),
            Err(TensorError::InvalidArgument(
                "derivative for aminmax is unsupported"
            ))
        ));
        assert!(x.grad().is_none());
    }
    Ok(())
}

#[test]
fn complex32_moment_forward_and_unsupported_backward_match_cpu() -> Result<()> {
    let scalar = |re, im| ComplexFloat16::new(Float16::from_f32(re), Float16::from_f32(im));
    let x = TypedTensor::new(vec![scalar(1.0, -1.0), scalar(3.0, 1.0)], &[2], true)?;
    let (variance, mean) = x.var_mean(None, 0.0, false)?;
    let TypedTensor::F16(ref cpu) = variance else {
        panic!("expected F16 variance")
    };
    assert_eq!(cpu.data(), &[Float16::from_f32(2.0)]);
    assert!(variance.backward().is_err());
    let gradient = TypedTensor::new(vec![scalar(1.0, 0.0)], &[], false)?;
    assert!(mean.backward_with(&gradient).is_err());
    assert!(x.grad().is_none());
    Ok(())
}

const DTYPES: [DType; 13] = [
    DType::Bool,
    DType::U8,
    DType::I8,
    DType::I16,
    DType::I32,
    DType::I64,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F64,
    DType::C32,
    DType::C64,
    DType::C128,
];

#[test]
#[ignore = "requires fixtures generated by tests/operator_fixtures.py"]
fn pytorch_reduction_parity() -> std::result::Result<(), Box<dyn Error>> {
    let bytes = fs::read(std::env::var("RUTORCH_OPERATOR_FIXTURES")?)?;
    let checkpoint = Checkpoint::from_bytes(&bytes)?;
    for device in [Device::Cpu, Device::Meta] {
        let floats = |values: &[f32], shape: &[usize], tracked: bool| {
            if device == Device::Cpu {
                TypedTensor::new(values.to_vec(), shape, tracked)
            } else {
                TypedTensor::empty(shape, DType::F32, device, tracked)
            }
        };
        let check = |name: &str, actual: &TypedTensor| -> std::result::Result<(), Box<dyn Error>> {
            assert_eq!(actual.device(), device, "{name}");
            let key = format!("reduce.{device}.{name}");
            let dtype = DTYPES
                .iter()
                .position(|&dtype| dtype == actual.dtype())
                .unwrap();
            let metadata: Vec<_> = [
                dtype as i64,
                actual.shape().len() as i64,
                i64::from(actual.requires_grad()),
                i64::from(actual.is_leaf()),
            ]
            .into_iter()
            .chain(
                actual
                    .shape()
                    .iter()
                    .chain(actual.strides())
                    .map(|&size| size as i64),
            )
            .collect();
            assert_eq!(
                metadata,
                checkpoint.index_tensor(&format!("{key}.meta"))?.data(),
                "{key}"
            );
            if device == Device::Cpu {
                let expected = checkpoint.typed_tensor(&format!("{key}.values"), false)?;
                compare_data(&key, actual, &expected);
            }
            Ok(())
        };

        let f = floats(
            &[0., 1., 2., 2., -1., 4., 1., 0., 0., 3., 1., 1.],
            &[2, 2, 3],
            true,
        )?;
        let transposed = f.transpose(0, 2)?;
        check(
            "sum_axes",
            &transposed.sum_dims(Some(&[-1, 0]), true, Some(DType::F64))?,
        )?;
        check(
            "mean_axes",
            &transposed.mean_dims(Some(&[2, 0]), false, None)?,
        )?;
        check("mean_input_grad", &{
            transposed
                .mean_dims(Some(&[2, 0]), false, None)?
                .sum()?
                .backward()?;
            f.grad().unwrap()
        })?;
        f.zero_grad();
        let p = transposed.prod_dim(-1, true, Some(DType::F64))?;
        check("prod_axis", &p)?;
        p.sum()?.backward()?;
        check("prod_input_grad", &f.grad().unwrap())?;
        let zeros = floats(&[0., 0., f32::INFINITY], &[3], true)?;
        let product = zeros.prod(None)?;
        check("product_multiple_zeros", &product)?;
        product.backward()?;
        check("product_multiple_zeros_grad", &zeros.grad().unwrap())?;
        zeros.zero_grad();
        let product = zeros.prod_dim(0, false, None)?;
        check("product_axis_multiple_zeros", &product)?;
        product.backward()?;
        check("product_axis_multiple_zeros_grad", &zeros.grad().unwrap())?;

        let signed = floats(&[0., -3., 2., -1., 4., 0.], &[2, 3], false)?.to_dtype(DType::I16)?;
        check("integer_sum", &signed.sum()?)?;
        check("sum_to_size", &signed.sum_to_size(&[3])?)?;
        check("sum_to_same_size", &signed.sum_to_size(&[2, 3])?)?;
        check(
            "integer_mean_cast",
            &signed.mean_dims(Some(&[0]), false, Some(DType::F64))?,
        )?;
        check("integer_prod", &signed.prod_dim(0, false, None)?)?;
        check(
            "boolean_sum",
            &signed.sum_dims(Some(&[0]), false, Some(DType::Bool))?,
        )?;
        check("boolean_prod", &signed.prod(Some(DType::Bool))?)?;
        check("integer_lse", &signed.logsumexp(&[1], false)?)?;
        check("any", &signed.any()?)?;
        check("all_axis", &signed.all_dims(Some(&[0]), true)?)?;
        check("count", &signed.count_nonzero_dims(&[1, 0])?)?;
        let byte_values = floats(&[2., 0., 6., 1., 0., 3.], &[2, 3], false)?
            .to_dtype(DType::U8)?
            .t()?;
        check("byte_all_none", &byte_values.all_dims(Some(&[]), false)?)?;
        check("byte_any_axis", &byte_values.any_dims(Some(&[-1]), true)?)?;

        let empty = TypedTensor::empty(&[2, 0, 3], DType::F32, device, true)?;
        check("empty_sum", &empty.sum_dim(1, false)?)?;
        check("empty_mean", &empty.mean_dim(1, false)?)?;
        check("empty_prod", &empty.prod_dim(1, true, None)?)?;
        check("empty_all", &empty.all_dims(Some(&[1]), false)?)?;
        check("empty_any", &empty.any_dims(Some(&[1]), false)?)?;
        check("empty_lse", &empty.logsumexp(&[1], false)?)?;
        check("empty_argmax_nonempty_axis", &empty.argmax(Some(0), false)?)?;
        check(
            "scalar_mean",
            &floats(&[12.], &[], true)?.mean_dim(-1, true)?,
        )?;

        let nan = f32::NAN;
        let x = floats(
            &[1., nan, 1., 3., nan, nan, nan, nan, 2., -1., 2., 2.],
            &[3, 4],
            true,
        )?;
        let n = x.nanmean(Some(&[1]), true, None)?;
        check("nanmean", &n)?;
        check("nansum", &x.nansum(Some(&[1]), false, Some(DType::F64))?)?;
        n.sum()?.backward()?;
        check("nanmean_grad", &x.grad().unwrap())?;
        x.zero_grad();
        let a = x.amax(&[-1], false)?;
        check("amax", &a)?;
        a.sum()?.backward()?;
        check("amax_grad", &x.grad().unwrap())?;
        x.zero_grad();
        let maximum = x.max()?;
        maximum.backward()?;
        check("max", &maximum)?;
        check("max_grad", &x.grad().unwrap())?;
        x.zero_grad();
        let (values, indices) = x.max_dim(1, true)?;
        check("max_dim_values", &values)?;
        check("max_dim_indices", &indices)?;
        values.sum()?.backward()?;
        check("max_dim_grad", &x.grad().unwrap())?;
        let (values, indices) = x.min_dim(-1, false)?;
        check("min_dim_values", &values)?;
        check("min_dim_indices", &indices)?;
        check("argmin", &x.argmin(None, true)?)?;
        check("argmax", &x.argmax(Some(-1), false)?)?;
        check("amin", &x.amin(&[0, 1], true)?)?;
        let (minimum, maximum) = x.aminmax(Some(1), true)?;
        check("aminmax_min", &minimum)?;
        check("aminmax_max", &maximum)?;

        let x = floats(
            &[1000., 1001., 1002., -1000., -1002., -1003.],
            &[2, 3],
            true,
        )?;
        let lse = x.logsumexp(&[-1], false)?;
        check("real_lse", &lse)?;
        lse.sum()?.backward()?;
        check("real_lse_grad", &x.grad().unwrap())?;
        let half =
            floats(&[512., 0.5, -512., 1., 0.25, 0.25], &[2, 3], false)?.to_dtype(DType::F16)?;
        check("half_sum", &half.sum_dim(1, false)?)?;
        check("half_mean", &half.mean_dim(1, false)?)?;
        check("half_nanmean", &half.nanmean(None, false, None)?)?;
        check("half_var", &half.var(Some(&[-1]), 1.0, false)?)?;

        let x = floats(
            &[3., 0., 15., 4., 4., 4., 2., 4., 6., 8., -1., 3.],
            &[2, 2, 3],
            true,
        )?;
        let (variance, mean) = x.var_mean(Some(&[-1, 0]), 0.5, true)?;
        check("var_mean_var", &variance)?;
        check("var_mean_mean", &mean)?;
        variance.add(&mean)?.sum()?.backward()?;
        check("var_mean_grad", &x.grad().unwrap())?;
        x.zero_grad();
        let (std, mean) = x.std_mean(Some(&[-1]), 1.0, false)?;
        check("std_mean_std", &std)?;
        check("std_mean_mean", &mean)?;
        std.sum()?.backward()?;
        check("std_mean_grad", &x.grad().unwrap())?;
        check("std_all", &x.std(None, 0.0, false)?)?;
        check("var_degenerate", &x.var(Some(&[1]), 3.0, true)?)?;

        let z = if device == Device::Cpu {
            TypedTensor::new(
                vec![
                    Complex32::new(1.0, 2.0),
                    Complex32::new(-2.0, 1.0),
                    Complex32::new(3.0, -1.0),
                    Complex32::new(0.5, 0.5),
                ],
                &[2, 2],
                true,
            )?
        } else {
            TypedTensor::empty(&[2, 2], DType::C64, device, true)?
        };
        check("complex_mean", &z.mean_dim(1, true)?)?;
        let prod = z.prod_dim(-1, false, None)?;
        check("complex_prod", &prod)?;
        prod.real()?.sum()?.backward()?;
        check("complex_prod_grad", &z.grad().unwrap())?;
        z.zero_grad();
        let lse = z.logsumexp(&[-1], false)?;
        check("complex_lse", &lse)?;
        lse.real()?.sum()?.backward()?;
        check("complex_lse_grad", &z.grad().unwrap())?;
        z.zero_grad();
        let var = z.var(None, 1.0, false)?;
        check("complex_var", &var)?;
        var.backward()?;
        check("complex_var_grad", &z.grad().unwrap())?;
    }
    Ok(())
}

fn compare_data(name: &str, actual: &TypedTensor, expected: &TypedTensor) {
    let near = |a: f64, b: f64, rtol: f64, atol: f64| {
        assert!(
            a == b
                || (a.is_nan() && b.is_nan())
                || (a.is_finite() && b.is_finite() && (a - b).abs() <= atol + b.abs() * rtol),
            "{name}: {a} differs from {b}"
        );
    };
    macro_rules! close {
        ($a:expr, $b:expr, $rtol:expr, $atol:expr) => {
            for (&a, &b) in $a.data().iter().zip($b.data().iter()) {
                near(a.into(), b.into(), $rtol, $atol);
            }
        };
    }
    match (actual, expected) {
        (TypedTensor::F32(a), TypedTensor::F32(b)) => close!(a, b, 2e-5, 5e-6),
        (TypedTensor::F64(a), TypedTensor::F64(b)) => close!(a, b, 2e-7, 1e-8),
        (TypedTensor::F16(a), TypedTensor::F16(b)) => {
            close!(a, b, 2e-3, Float16::from_f32(1e-4).into())
        }
        (TypedTensor::I64(a), TypedTensor::I64(b)) => assert_eq!(a.data(), b.data(), "{name}"),
        (TypedTensor::I16(a), TypedTensor::I16(b)) => assert_eq!(a.data(), b.data(), "{name}"),
        (TypedTensor::U8(a), TypedTensor::U8(b)) => assert_eq!(a.data(), b.data(), "{name}"),
        (TypedTensor::Bool(a), TypedTensor::Bool(b)) => assert_eq!(a.data(), b.data(), "{name}"),
        (TypedTensor::C64(a), TypedTensor::C64(b)) => {
            for (&a, &b) in a.data().iter().zip(b.data().iter()) {
                near(a.re.into(), b.re.into(), 2e-5, 5e-6);
                near(a.im.into(), b.im.into(), 2e-5, 5e-6);
            }
        }
        _ => panic!("unexpected reduction fixture dtype for {name}"),
    }
}
