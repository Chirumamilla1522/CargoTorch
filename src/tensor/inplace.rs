use crate::{
    check_length, is_grad_enabled, DType, Error, FloatElement, NumericElement, NumericMath, Result,
    TensorElement,
};

use super::{broadcast_index, broadcast_shape, broadcast_strides, CpuTensor};

impl<T: TensorElement> CpuTensor<T> {
    /// Returns the number of in-place updates to this tensor's shared storage.
    pub fn version(&self) -> u64 {
        self.0.storage.version()
    }

    /// Fills the tensor and all of its aliases at the written positions.
    pub fn fill_(&self, value: T) -> Result<()> {
        self.check_grad_for_write(false)?;
        self.update_values(|_, _| value)
    }

    pub fn zero_(&self) -> Result<()> {
        self.fill_(T::ZERO)
    }

    pub fn copy_(&self, source: &Self) -> Result<()> {
        if self.same_positions(source) {
            self.check_grad_for_write(source.requires_grad())?;
            return self.0.storage.bump_version();
        }
        self.binary_inplace(source, |_, value| value)
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub fn add_(&self, other: &Self) -> Result<()> {
        self.add_scaled_(other, T::ONE)
    }

    pub fn add_scaled_(&self, other: &Self, alpha: T) -> Result<()> {
        let alpha = alpha.to_opmath();
        self.binary_inplace(other, |left, right| {
            T::from_opmath(left.to_opmath() + alpha * right.to_opmath())
        })
    }

    /// Writes `self + alpha * other` to an output with the broadcast result shape.
    pub fn add_scaled_out(&self, other: &Self, alpha: T, output: &Self) -> Result<()> {
        if is_grad_enabled()
            && (self.requires_grad() || other.requires_grad() || output.requires_grad())
        {
            return Err(Error::InvalidArgument(
                "out= operations do not support automatic differentiation",
            ));
        }
        let shape = broadcast_shape(self.shape(), other.shape())?;
        if output.shape() != shape {
            return Err(Error::InvalidArgument(
                "out= destination must already have the broadcast result shape",
            ));
        }
        output.check_write_layout()?;
        output.check_partial_overlap(self)?;
        output.check_partial_overlap(other)?;
        if output.numel() == 0 {
            return output.0.storage.bump_version();
        }

        // Snapshots preserve input values when an operand is also the output.
        let left = self.data();
        let right = other.data();
        let left_strides = broadcast_strides(self.shape(), shape.len());
        let right_strides = broadcast_strides(other.shape(), shape.len());
        let alpha = alpha.to_opmath();
        output.update_values(|_, index| {
            let left = left[broadcast_index(index, &shape, &left_strides)].to_opmath();
            let right = right[broadcast_index(index, &shape, &right_strides)].to_opmath();
            T::from_opmath(left + alpha * right)
        })
    }

    pub fn sub_(&self, other: &Self) -> Result<()> {
        self.sub_scaled_(other, T::ONE)
    }

    pub fn sub_scaled_(&self, other: &Self, alpha: T) -> Result<()> {
        let alpha = alpha.to_opmath();
        self.binary_inplace(other, |left, right| {
            T::from_opmath(left.to_opmath() - alpha * right.to_opmath())
        })
    }

    pub fn mul_(&self, other: &Self) -> Result<()> {
        self.binary_inplace(other, |left, right| left * right)
    }

    pub fn div_(&self, other: &Self) -> Result<()> {
        if T::DTYPE == DType::C32 {
            return Err(Error::InvalidArgument(
                "CPU complex32 division is unsupported",
            ));
        }
        self.binary_inplace(other, |left, right| left / right)
    }
}

impl<T: FloatElement> CpuTensor<T> {
    pub fn relu_(&self) -> Result<()> {
        self.check_grad_for_write(false)?;
        self.check_write_layout()?;
        self.update_values(|value, _| super::relu_value(value))
    }
}

impl<T: TensorElement> CpuTensor<T> {
    fn binary_inplace(&self, other: &Self, forward: impl Fn(T, T) -> T) -> Result<()> {
        self.check_grad_for_write(other.requires_grad())?;
        let shape = broadcast_shape(self.shape(), other.shape())?;
        if self.shape() != shape {
            return Err(Error::InvalidArgument(
                "in-place broadcasting cannot change the destination shape",
            ));
        }
        self.check_write_layout()?;
        self.check_partial_overlap(other)?;
        if self.numel() == 0 {
            return self.0.storage.bump_version();
        }
        if self.same_positions(other) {
            return self.update_values(|value, _| forward(value, value));
        }
        let source: &[T] = &other.data();
        if self.shape() == other.shape() {
            return self.update_values(|value, index| forward(value, source[index]));
        }
        let strides = broadcast_strides(other.shape(), shape.len());
        self.update_values(|value, index| {
            forward(value, source[broadcast_index(index, &shape, &strides)])
        })
    }

    pub(super) fn check_grad_for_write(&self, source_requires_grad: bool) -> Result<()> {
        if is_grad_enabled() && (self.requires_grad() || source_requires_grad) {
            let message = if self.requires_grad() && self.is_leaf() {
                "in-place operation on a trainable leaf requires no_grad"
            } else {
                "autograd recording for in-place operations is unsupported"
            };
            return Err(Error::InvalidArgument(message));
        }
        Ok(())
    }

    pub(crate) fn check_write_layout(&self) -> Result<()> {
        if self.numel() != 0
            && self
                .shape()
                .iter()
                .zip(self.strides())
                .any(|(&size, &stride)| size > 1 && stride == 0)
        {
            return Err(Error::InvalidArgument(
                "multiple destination elements refer to the same storage position",
            ));
        }
        Ok(())
    }

    fn check_partial_overlap(&self, other: &Self) -> Result<()> {
        let left = &self.0.layout;
        let right = &other.0.layout;
        if self.id() != other.id()
            && self.shares_storage(other)
            && left.len != 0
            && right.len != 0
            && left.is_non_overlapping_dense()
            && right.is_non_overlapping_dense()
            && left.offset < right.offset + right.len
            && right.offset < left.offset + left.len
            && (left.offset != right.offset
                || left.len != right.len
                || left.strides != right.strides)
        {
            return Err(Error::InvalidArgument(
                "in-place source and destination partially overlap",
            ));
        }
        Ok(())
    }

    fn same_positions(&self, other: &Self) -> bool {
        self.shares_storage(other)
            && self.shape() == other.shape()
            && self.strides() == other.strides()
            && self.storage_offset() == other.storage_offset()
            && self.is_conj() == other.is_conj()
            && self.0.layout.negated == other.0.layout.negated
    }

    pub(super) fn update_values(&self, mut update: impl FnMut(T, usize) -> T) -> Result<()> {
        let layout = &self.0.layout;
        if layout.len == 0 {
            return self.0.storage.bump_version();
        }
        self.0.storage.write(|storage| {
            for index in 0..layout.len {
                let value = &mut storage[layout.position(index)];
                *value = layout.logical_value(update(layout.logical_value(*value), index));
            }
        })
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(crate) fn sgd_update(&self, gradient: &[T], rate: f64) -> Result<()> {
        check_length(self.numel(), gradient.len())?;
        let rate = T::OpMath::from_f64(rate);
        self.update_values(|value, index| {
            T::from_opmath(value.to_opmath() - rate * gradient[index].to_opmath())
        })
    }
}
