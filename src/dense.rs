use std::rc::Rc;

use crate::{check_length, numel, Result};

/// An immutable, contiguous row-major tensor of non-autograd values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseTensor<T> {
    data: Rc<[T]>,
    shape: Rc<[usize]>,
}

impl<T> DenseTensor<T> {
    pub fn new(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        check_length(numel(shape)?, data.len())?;
        Ok(Self {
            data: data.into(),
            shape: shape.into(),
        })
    }

    pub fn data(&self) -> &[T] {
        &self.data
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        check_length(numel(shape)?, self.data.len())?;
        Ok(Self {
            data: self.data.clone(),
            shape: shape.into(),
        })
    }
}

pub type IndexTensor = DenseTensor<i64>;
pub type BoolTensor = DenseTensor<bool>;
