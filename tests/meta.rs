use std::{error::Error, fs};

use rutorch::{
    checkpoint::{self, Checkpoint, CheckpointError, CheckpointTensor},
    no_grad, DType, Device, Error as TensorError, Result, ScalarValue, TypedTensor,
};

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

fn meta(shape: &[usize], dtype: DType, tracked: bool) -> TypedTensor {
    TypedTensor::empty(shape, dtype, Device::Meta, tracked).unwrap()
}

#[test]
fn allocation_and_transfers_dispatch_by_device() -> Result<()> {
    let x = TypedTensor::empty_strided(&[3, 2], &[1, 3], DType::I32, "cpu".parse()?, false)?;
    let TypedTensor::I32(cpu) = &x else {
        panic!("expected I32 CPU tensor")
    };
    assert_eq!(cpu.device(), Device::Cpu);
    assert_eq!(cpu.data(), &[0; 6]);
    x.fill_(ScalarValue::Integer(7))?;
    assert_eq!(cpu.data(), &[7; 6]);
    assert_eq!(x.stride(-1)?, 3);
    assert!(!x.is_contiguous());

    let same = x.to_device(Device::Cpu)?;
    assert_eq!(same.version(), 1);
    let metadata = x.to_device_dtype("meta".parse()?, DType::F64)?;
    assert!(metadata.is_meta());
    assert_eq!(metadata.dtype(), DType::F64);
    assert_eq!(metadata.version(), 0);
    assert_eq!(metadata.strides(), x.strides());
    assert_eq!(
        metadata.to_device(Device::Cpu).unwrap_err(),
        TensorError::NoData
    );
    assert!(matches!(
        checkpoint::to_bytes_typed([("meta", CheckpointTensor::Typed(&metadata))]),
        Err(CheckpointError::Shape(TensorError::NoData))
    ));
    let cuda = "cuda:12".parse::<Device>()?;
    assert_eq!(cuda, Device::Cuda(Some(12)));
    assert_eq!(cuda.to_string(), "cuda:12");
    assert!("cuda:02".parse::<Device>().is_err());
    assert_eq!(
        x.to_device(cuda).unwrap_err(),
        TensorError::UnsupportedDevice(cuda)
    );
    assert!(TypedTensor::zeros(&[], DType::F32, Device::Mps, false).is_err());
    assert!(TypedTensor::empty(&[2], DType::I32, Device::Meta, true).is_err());
    assert!(TypedTensor::empty(&[usize::MAX, 2], DType::F32, Device::Meta, false).is_err());
    Ok(())
}

#[test]
fn large_metadata_and_gradients_require_no_element_storage() -> Result<()> {
    let x = meta(&[20_000, 100_000], DType::F32, true);
    let y = meta(&[20_000, 1], DType::F32, true);
    x.mul(&y)?.sum()?.backward()?;
    assert_eq!(x.grad().unwrap().shape(), x.shape());
    assert_eq!(y.grad().unwrap().shape(), y.shape());
    let alias = x.transpose(-1, -2)?;
    let output = alias.mul(&alias)?.sum()?;
    no_grad(|| alias.zero_())?;
    assert_eq!(x.version(), 1);
    assert!(matches!(
        output.backward(),
        Err(TensorError::ModifiedInPlace {
            expected: 0,
            actual: 1
        })
    ));
    x.zero_grad();
    assert!(x.grad().is_none());
    Ok(())
}

#[test]
fn value_requests_and_cross_device_gradients_fail_explicitly() -> Result<()> {
    let cpu = TypedTensor::ones(&[2, 3], DType::F32, Device::Cpu, true)?;
    let converted = cpu.to_device(Device::Meta)?;
    assert!(!converted.is_leaf());
    assert_eq!(
        converted.sum()?.backward().unwrap_err(),
        TensorError::NoData
    );
    assert!(cpu.grad().is_none());
    assert!(!cpu
        .to_device_dtype(Device::Meta, DType::I64)?
        .requires_grad());

    let metadata = meta(&[2, 3], DType::F32, true);
    assert!(matches!(
        metadata.add(&cpu),
        Err(TensorError::DeviceMismatch { .. })
    ));
    let scalar = TypedTensor::ones(&[], DType::F32, Device::Cpu, true)?;
    assert_eq!(
        metadata.add(&scalar)?.sum()?.backward().unwrap_err(),
        TensorError::NoData
    );
    assert!(metadata.grad().is_none());
    let untracked_scalar = scalar.detach();
    metadata.add(&untracked_scalar)?.sum()?.backward()?;
    assert_eq!(metadata.grad().unwrap().shape(), &[2, 3]);
    Ok(())
}

#[test]
fn cpu_and_meta_share_preserved_stride_order() -> Result<()> {
    let input = TypedTensor::new((0..12).map(|i| i as f32).collect(), &[3, 4], true)?;
    let view = input.as_strided(&[2, 4], &[8, 1], None)?.transpose(0, 1)?;
    let copied = view.clone_tensor();
    let converted = copied.to_dtype(DType::F64)?;
    let TypedTensor::F64(cpu) = &converted else {
        panic!("expected F64 CPU tensor")
    };
    assert_eq!(converted.strides(), &[1, 4]);
    assert_eq!(converted.strides(), view.to_device(Device::Meta)?.strides());
    assert_eq!(cpu.data(), &[0., 8., 1., 9., 2., 10., 3., 11.]);
    converted.sum()?.backward()?;
    let Some(TypedTensor::F32(gradient)) = input.grad() else {
        panic!("expected input gradient")
    };
    assert_eq!(
        gradient.data(),
        &[1., 1., 1., 1., 0., 0., 0., 0., 1., 1., 1., 1.]
    );
    Ok(())
}

#[test]
#[ignore = "requires PyTorch-generated fixtures from tests/operator_fixtures.py"]
fn pytorch_meta_parity() -> std::result::Result<(), Box<dyn Error>> {
    let bytes = fs::read(std::env::var("RUTORCH_OPERATOR_FIXTURES")?)?;
    let reference = Checkpoint::from_bytes(&bytes)?;
    let compare = |name: &str, actual: &TypedTensor| -> std::result::Result<(), Box<dyn Error>> {
        assert!(actual.is_meta(), "{name}");
        let dtype = DTYPES
            .iter()
            .position(|&kind| kind == actual.dtype())
            .unwrap();
        let metadata: Vec<_> = [
            dtype as i64,
            i64::from(actual.is_conj()),
            i64::from(actual.is_contiguous()),
            i64::from(actual.requires_grad()),
            i64::from(actual.is_leaf()),
            actual.version() as i64,
            actual.storage_offset() as i64,
            actual.shape().len() as i64,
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
        let expected = reference.index_tensor(&format!("meta.{name}"))?;
        if name.ends_with("_grad") {
            // PyTorch may create a gradient by copying into a fresh allocation,
            // so the initial version depends on the backward implementation.
            assert_eq!(metadata[..5], expected.data()[..5], "{name}");
            assert_eq!(metadata[6..], expected.data()[6..], "{name}");
        } else {
            assert_eq!(metadata.as_slice(), expected.data(), "{name}");
        }
        Ok(())
    };

    let original = meta(&[3, 4], DType::F32, true);
    let transposed = original.transpose(0, 1)?;
    let dense = meta(&[4, 3], DType::F32, false);
    compare("transpose", &transposed)?;
    compare("transpose_add", &transposed.add(&dense)?)?;
    compare("dense_add", &dense.add(&transposed)?)?;
    compare("render_contiguous", &transposed.contiguous())?;
    compare("reshape_copy", &transposed.reshape_inferred(&[-1])?)?;
    assert!(transposed.view(&[-1]).is_err());
    let stepped = original
        .as_strided(&[3, 2], &[4, 2], Some(1))?
        .transpose(0, 1)?;
    compare("strided_storage_offset", &stepped)?;
    compare("cast_preserve_order", &stepped.to_dtype(DType::BF16)?)?;
    let cpu = TypedTensor::ones(&[3, 4], DType::F32, Device::Cpu, false)?;
    let cpu_view = cpu.as_strided(&[2, 4], &[8, 1], None)?.transpose(0, 1)?;
    compare("convert_preserve_order", &cpu_view.to_device(Device::Meta)?)?;
    let tracked_view = no_grad(|| original.transpose(0, 1))?;
    compare("no_grad_view", &tracked_view)?;
    let overlap = meta(&[1], DType::F32, false).as_strided(&[2, 3], &[1, 1], Some(5))?;
    compare("unbacked_storage", &overlap)?;
    compare(
        "factory_strided",
        &TypedTensor::empty_strided(&[3, 2], &[1, 3], DType::I64, Device::Meta, false)?,
    )?;

    let expanded = meta(&[3, 1], DType::F32, false).expand(&[2, -1, 4])?;
    compare("expand_permute", &expanded.permute(&[1, 0, 2])?)?;
    let empty = meta(&[1, 0, 3], DType::F32, false).permute(&[2, 0, 1])?;
    compare(
        "empty_binary",
        &empty.add(&meta(&[3, 1, 0], DType::F32, false))?,
    )?;
    compare("integer_sum", &meta(&[2, 3], DType::Bool, false).sum()?)?;
    let scalar = TypedTensor::ones(&[], DType::F64, Device::Cpu, false)?;
    compare(
        "mixed_scalar",
        &meta(&[2, 3], DType::I16, false).div(&scalar)?,
    )?;

    let matrix = meta(&[2, 3, 4], DType::F32, true);
    let other = meta(&[1, 4, 5], DType::F32, true);
    let product = matrix.matmul(&other)?;
    compare("batch_product", &product)?;
    product.sum()?.backward()?;
    compare("matrix_grad", &matrix.grad().unwrap())?;
    compare("matrix_broadcast_grad", &other.grad().unwrap())?;
    let vector = meta(&[3], DType::F32, false);
    let batch = meta(&[2, 4, 3], DType::F64, false).transpose(-1, -2)?;
    compare("folded_matmul_dtype", &vector.matmul(&batch)?)?;
    let left = meta(&[2, 3, 4], DType::F64, false);
    let right = meta(&[2, 4, 5], DType::F32, false);
    compare("batched_matmul_dtype", &left.matmul(&right)?)?;
    let left = meta(&[2, 3], DType::I16, false);
    let right = meta(&[3], DType::I8, false);
    compare("matvec_dtype", &left.matmul(&right)?)?;

    let complex = meta(&[3, 2], DType::C64, true).transpose(0, 1)?;
    let conjugated = complex.conj();
    compare("conj", &conjugated)?;
    compare("imag", &conjugated.imag()?)?;
    compare("resolve_conj", &conjugated.resolve_conj())?;
    compare("real_pairs", &complex.view_as_real()?)?;
    compare("complex_pairs", &complex.view_as_real()?.view_as_complex()?)?;
    assert!(conjugated.view_as_real().is_err());
    let real_operand = meta(&[1, 3], DType::F32, true);
    let imag_operand = TypedTensor::zeros(&[], DType::F32, Device::Cpu, false)?;
    let combined = TypedTensor::complex(&real_operand, &imag_operand)?;
    compare("complex", &combined)?;
    combined.backward_with(&meta(&[1, 3], DType::C64, false))?;
    compare("complex_grad", &real_operand.grad().unwrap())?;
    let odd = meta(&[6], DType::F32, false).as_strided(&[2, 2], &[2, 1], Some(1))?;
    assert!(odd.view_as_complex().is_err());

    transposed.add(&dense)?.sum()?.backward()?;
    compare("view_grad", &original.grad().unwrap())?;
    let leaf = TypedTensor::empty_strided(&[3, 4], &[1, 3], DType::F32, Device::Meta, true)?;
    leaf.sum()?.backward()?;
    compare("strided_leaf_grad", &leaf.grad().unwrap())?;
    let non_dense = TypedTensor::empty_strided(&[3, 4], &[8, 1], DType::F32, Device::Meta, true)?;
    non_dense.sum()?.backward()?;
    compare("non_dense_leaf_grad", &non_dense.grad().unwrap())?;
    no_grad(|| transposed.zero_())?;
    compare("shared_version", &original)?;
    Ok(())
}
