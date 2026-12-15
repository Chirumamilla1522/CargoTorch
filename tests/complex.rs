use std::{error::Error, fs};

use rutorch::{
    checkpoint::{self, Checkpoint, CheckpointTensor},
    no_grad, Complex, Complex32, Complex64, ComplexFloat16, CpuTensor, DType, Error as TensorError,
    Float16, FloatElement, NumericElement, Result, Tensor, TypedTensor,
};

#[test]
fn conjugation_is_a_live_storage_view() -> Result<()> {
    let base = CpuTensor::new(
        vec![Complex32::new(1., 2.), Complex32::new(3., 4.)],
        &[1, 2],
        false,
    )?;
    let view = base.conj().transpose2d()?;
    assert!(view.is_conj());
    assert!(view.shares_storage(&base));
    assert_eq!(
        view.data(),
        &[Complex32::new(1., -2.), Complex32::new(3., -4.)]
    );

    let inner = view.select(0, 1)?;
    inner.fill_(Complex32::new(7., 8.))?;
    assert_eq!(base.data()[1], Complex32::new(7., -8.));
    assert_eq!(view.data()[1], Complex32::new(7., 8.));
    assert_eq!(inner.version(), base.version());
    let resolved = view.resolve_conj();
    assert!(!resolved.is_conj());
    assert!(!resolved.shares_storage(&base));
    assert_eq!(resolved.data(), view.data());
    assert!(view.conj().shares_storage(&base));
    assert_eq!(view.conj().data(), base.data());

    inner.conj_physical_()?;
    assert_eq!(base.data()[1], Complex32::new(7., 8.));
    assert_eq!(resolved.data()[1], Complex32::new(7., 8.));
    Ok(())
}

#[test]
fn complex32_uses_half_components_and_an_explicit_gradient() -> Result<()> {
    let half = |value| Float16::from_f32(value);
    let left = CpuTensor::scalar(ComplexFloat16::new(half(1.), half(2.)), true);
    let right = CpuTensor::scalar(ComplexFloat16::new(half(0.), half(3.)), true);
    let prod = left.mul(&right)?;
    assert_eq!(prod.data(), &[ComplexFloat16::new(half(-6.), half(3.))]);
    assert!(prod.backward().is_err());
    prod.backward_with(&[ComplexFloat16::new(half(1.), half(0.))])?;
    assert_eq!(
        left.grad(),
        Some(vec![ComplexFloat16::new(half(0.), half(-3.))])
    );
    assert_eq!(
        right.grad(),
        Some(vec![ComplexFloat16::new(half(1.), half(-2.))])
    );

    let reals = TypedTensor::new(vec![half(2.)], &[1], false)?;
    let promoted = reals.add(&CpuTensor::scalar(Complex32::new(0.5, 2.), false).into())?;
    assert_eq!(promoted.dtype(), DType::C32);
    assert!(prod.div(&right).is_err());
    Ok(())
}

#[test]
fn component_views_share_values_and_versions_across_dtypes() -> Result<()> {
    let value = CpuTensor::scalar(Complex32::new(1., 2.), true);
    let snapshot = value.view_as_real()?.data();
    let saved = value.mul(&value)?;
    let real = value.real()?;
    let conjugate = value.conj();
    let imag = conjugate.imag()?;
    assert!(real.shares_storage(&value));
    assert!(imag.shares_storage(&value));
    assert!(conjugate.view_as_real().is_err());
    assert_eq!(imag.data(), &[-2.]);
    no_grad(|| imag.fill_(4.))?;
    assert_eq!(value.data(), &[Complex32::new(1., -4.)]);
    assert_eq!(snapshot, &[1., 2.]);
    assert_eq!(real.version(), 1);
    assert!(matches!(
        saved.backward_with(&[Complex32::new(1., 0.)]),
        Err(TensorError::ModifiedInPlace { .. })
    ));

    imag.add(&real)?.backward()?;
    assert_eq!(value.grad(), Some(vec![Complex32::new(1., -1.)]));
    let both = value.view_as_real()?;
    let roundtrip = both.view_as_complex()?;
    assert!(roundtrip.shares_storage(&value));
    no_grad(|| roundtrip.fill_(Complex32::new(2., 5.)))?;
    assert_eq!(both.data(), &[2., 5.]);
    assert_eq!(value.version(), 2);
    Ok(())
}

#[test]
fn complex_reinterpretation_checks_strides_and_offsets() -> Result<()> {
    let raw = Tensor::new((0..12).map(|i| i as f32).collect(), &[3, 4], false)?;
    let pairs = raw.narrow(1, 2, 2)?.view_as_complex()?;
    assert_eq!(pairs.strides(), &[2]);
    assert_eq!(pairs.storage_offset(), 1);
    assert_eq!(pairs.data()[1], Complex32::new(6., 7.));
    pairs.select(0, 1)?.imag()?.zero_()?;
    assert_eq!(raw.data()[7], 0.);
    assert!(raw.slice(1, None, None, 2)?.view_as_complex().is_err());
    assert!(raw.narrow(1, 1, 2)?.view_as_complex().is_err());
    assert!(raw.view_as_complex().is_err());
    let odd_stride = Tensor::new(vec![0.; 6], &[2, 3], false)?;
    assert!(odd_stride.narrow(1, 0, 2)?.view_as_complex().is_err());

    let odd_storage = Tensor::new(vec![1., 2., 3., 4., 5.], &[5], false)?;
    let restored = odd_storage
        .narrow(0, 0, 4)?
        .reshape(&[2, 2])?
        .view_as_complex()?
        .view_as_real()?;
    restored.as_strided(&[1], &[1], Some(4))?.fill_(9.)?;
    assert_eq!(odd_storage.data(), &[1., 2., 3., 4., 9.]);
    Ok(())
}

#[test]
fn safetensors_reserves_complex_checkpoint_encoding_for_c64() -> Result<()> {
    let value = TypedTensor::from(CpuTensor::scalar(Complex64::new(1., 2.), false));
    assert!(matches!(
        checkpoint::to_bytes_typed([("z", CheckpointTensor::Typed(&value))]),
        Err(checkpoint::CheckpointError::Tensor { .. })
    ));
    Ok(())
}

type TestResult<T = ()> = std::result::Result<T, Box<dyn Error>>;

#[test]
#[ignore = "requires fixtures generated by tests/operator_fixtures.py"]
fn pytorch_complex_parity() -> TestResult {
    let path = std::env::var_os("RUTORCH_OPERATOR_FIXTURES").ok_or("missing fixture path")?;
    let data = fs::read(path)?;
    let checkpoint = Checkpoint::from_bytes(&data)?;
    check_cpu(&checkpoint, "c64", 2e-6, |value| match value {
        TypedTensor::F32(tensor) => Some(tensor),
        _ => None,
    })?;
    check_cpu(&checkpoint, "c128", 2e-13, as_f64)?;

    let read = |name, grad| -> TestResult<_> {
        let key = format!("cx.parts.{name}");
        as_f64(checkpoint.typed_tensor(&key, grad)?).ok_or_else(|| key.into())
    };
    let real = read("real", true)?;
    let imag = read("imag", true)?;
    let factor = checkpoint.tensor("cx.parts.factor", true)?;
    let output = TypedTensor::complex(&real.clone().into(), &imag.clone().into())?
        .mul(&factor.clone().into())?;
    let TypedTensor::C128(output) = output else {
        panic!("expected complex128")
    };
    let expected = load_complex(&checkpoint, "cx.parts.value", false, &as_f64)?;
    compare_complex(&output.data(), &expected.data(), 2e-13);
    let loss = output.abs().sum().add(
        &output
            .imag()?
            .sum()
            .mul(&CpuTensor::scalar(0.2f64, false))?,
    )?;
    loss.backward()?;
    compare(&loss.data(), &read("loss", false)?.data(), 2e-13);
    compare(
        &real.grad().unwrap(),
        &read("real_grad", false)?.data(),
        2e-13,
    );
    compare(
        &imag.grad().unwrap(),
        &read("imag_grad", false)?.data(),
        2e-13,
    );
    compare(
        &factor.grad().unwrap(),
        &checkpoint.tensor("cx.parts.factor_grad", false)?.data(),
        1e-6,
    );

    let source = checkpoint.tensor("cx.reinterpret.source", true)?;
    let complex = source.narrow(1, 2, 2)?.view_as_complex()?;
    assert!(complex.shares_storage(&source));
    let view = complex.conj().imag()?;
    let value = view.mul(&view)?.sum();
    value.backward()?;
    compare(
        &value.data(),
        &checkpoint.tensor("cx.reinterpret.loss", false)?.data(),
        1e-6,
    );
    compare(
        &source.grad().unwrap(),
        &checkpoint.tensor("cx.reinterpret.grad", false)?.data(),
        1e-6,
    );

    let name = "cx.checkpoint.c64";
    let raw = checkpoint.typed_tensor(name, true)?;
    let copy = raw.conj();
    let encoded = checkpoint::to_bytes_typed([(name, CheckpointTensor::Typed(&copy))])?;
    let path = std::env::var_os("RUTORCH_COMPLEX_ROUNDTRIP").ok_or("missing output path")?;
    fs::write(path, encoded)?;
    Ok(())
}

fn check_cpu<R: FloatElement>(
    checkpoint: &Checkpoint<'_>,
    kind: &str,
    tolerance: f64,
    extract: impl Fn(TypedTensor) -> Option<CpuTensor<R>>,
) -> TestResult
where
    Complex<R>: NumericElement,
{
    for case in ["binary", "matmul", "analytic", "vdot"] {
        let load = |key, tracked| {
            load_complex(
                checkpoint,
                &format!("cx.{kind}.{case}.{key}"),
                tracked,
                &extract,
            )
        };
        let a = load("a", true)?;
        let b = (case != "analytic").then(|| load("b", true)).transpose()?;
        let result = match (&b, case) {
            (Some(b), "binary") => {
                let offset = CpuTensor::scalar(Complex::new(R::ONE, R::from_f64(0.125)), false);
                a.mul(b)?.div(&b.add(&offset)?)?.conj()
            }
            (Some(b), "matmul") => a.conj().transpose2d()?.matmul(b)?,
            (Some(b), "vdot") => a.vdot(b)?,
            (None, "analytic") => a.log().exp(),
            _ => unreachable!(),
        };
        compare_complex(&result.data(), &load("value", false)?.data(), tolerance);
        result.backward_with(&load("upstream", false)?.data())?;
        compare_complex(
            &a.grad().unwrap(),
            &load("a_grad", false)?.data(),
            tolerance,
        );
        if let Some(b) = b {
            compare_complex(
                &b.grad().unwrap(),
                &load("b_grad", false)?.data(),
                tolerance,
            );
        }
    }
    Ok(())
}

fn load_complex<R: FloatElement>(
    checkpoint: &Checkpoint<'_>,
    name: &str,
    tracked: bool,
    extract: &impl Fn(TypedTensor) -> Option<CpuTensor<R>>,
) -> TestResult<CpuTensor<Complex<R>>>
where
    Complex<R>: NumericElement,
{
    let raw = extract(checkpoint.typed_tensor(name, false)?).ok_or("missing real components")?;
    let (component_dim, shape) = raw.shape().split_last().ok_or("missing component axis")?;
    assert_eq!(*component_dim, 2);
    let values = raw
        .data()
        .chunks_exact(2)
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect();
    Ok(CpuTensor::new(values, shape, tracked)?)
}

fn compare_complex<R: FloatElement>(a: &[Complex<R>], b: &[Complex<R>], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        compare(&[a.re, a.im], &[b.re, b.im], tolerance);
    }
}

fn compare<R: FloatElement>(a: &[R], b: &[R], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (a.into(), b.into());
        assert!((a - b).abs() <= tolerance * (1.0 + b.abs()), "{a} != {b}");
    }
}

fn as_f64(value: TypedTensor) -> Option<CpuTensor<f64>> {
    match value {
        TypedTensor::F64(value) => Some(value),
        _ => None,
    }
}
