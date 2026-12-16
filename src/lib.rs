//! Strided CPU and Meta tensors, reverse-mode automatic differentiation, and training in Rust.

mod dense;
mod device;
mod dtype;
mod grad_mode;
mod tensor;

pub mod checkpoint;
pub mod nn;
pub mod optim;

pub use dense::{BoolTensor, DenseTensor, IndexTensor};
pub use device::Device;
pub use dtype::{
    BFloat16, Complex, Complex32, Complex64, ComplexFloat16, DType, Float16, FloatElement,
    FloatMath, NumericElement, NumericMath, ScalarValue, TensorElement,
};
pub use grad_mode::{enable_grad, is_grad_enabled, no_grad};
pub use tensor::{
    CpuTensor, DivisionRounding, IndexedReduction, MetaTensor, QuantileInterpolation, Tensor,
    TensorData, TypedTensor,
};

use std::error;
use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    ShapeOverflow,
    Length {
        expected: usize,
        actual: usize,
    },
    Broadcast {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    Target {
        index: usize,
        label: usize,
        classes: usize,
    },
    ModifiedInPlace {
        expected: u64,
        actual: u64,
    },
    UnsupportedDevice(Device),
    DeviceMismatch {
        left: Device,
        right: Device,
    },
    OutputCast {
        from: DType,
        to: DType,
    },
    NoData,
    InvalidArgument(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow => write!(formatter, "tensor size overflows usize"),
            Self::Length { expected, actual } => {
                write!(formatter, "expected {expected} values, received {actual}")
            }
            Self::Broadcast { left, right } => {
                write!(formatter, "shapes {left:?} and {right:?} cannot broadcast")
            }
            Self::Target {
                index,
                label,
                classes,
            } => {
                write!(
                    formatter,
                    "target {index} has label {label} outside 0..{classes}"
                )
            }
            Self::ModifiedInPlace { expected, actual } => {
                write!(
                    formatter,
                    "a tensor needed for backward was modified in place (expected version {expected}, found {actual})"
                )
            }
            Self::UnsupportedDevice(device) => write!(formatter, "device {device} is unsupported"),
            Self::DeviceMismatch { left, right } => {
                write!(
                    formatter,
                    "tensors are on different devices ({left} and {right})"
                )
            }
            Self::OutputCast { from, to } => write!(
                formatter,
                "result type {} can't be cast to the desired output type {}",
                from.scalar_type_name(),
                to.scalar_type_name(),
            ),
            Self::NoData => formatter.write_str("cannot copy values out of a meta tensor"),
            Self::InvalidArgument(message) => formatter.write_str(message),
        }
    }
}

impl error::Error for Error {}

pub(crate) fn numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        .ok_or(Error::ShapeOverflow)
}

pub(crate) fn check_length(expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::Length { expected, actual })
    }
}
