//! Contiguous CPU tensors, reverse-mode automatic differentiation, and basic training in Rust.

mod dense;
mod tensor;

pub mod checkpoint;
pub mod nn;
pub mod optim;

pub use dense::{BoolTensor, DenseTensor, IndexTensor};
pub use tensor::Tensor;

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
