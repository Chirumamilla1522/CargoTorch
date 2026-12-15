use crate::{numel, DType, Device, Error, Result, ScalarValue, TensorElement};

use crate::tensor::{
    broadcast_shape,
    layout::Layout,
    mask::Mask,
    meta::MetaTensor,
    selection::{IndexWrites, Write},
    SavedVersion,
};

use super::{
    selection::{signed_sizes, validate_scalar},
    TypedTensor,
};

const COMPLEX32_SCATTER: &str = "CPU masked scatter does not support complex32";

impl TypedTensor {
    /// Chooses one value from two broadcastable tensors at each condition position.
    pub fn where_tensor(&self, when_true: &Self, when_false: &Self) -> Result<Self> {
        let device = where_device([self, when_true, when_false])?;
        let condition = if device == Device::Cpu && self.dtype() == DType::U8 {
            self.to_dtype(DType::Bool)?
        } else {
            self.check_mask_dtype(false)?;
            self.clone()
        };
        let dtype = when_true.result_type(when_false);
        let when_true = when_true.to_dtype(dtype)?;
        let when_false = when_false.to_dtype(dtype)?;
        let shape = mask_shape(&condition, &when_true, &when_false)?;
        let len = numel(&shape)?;
        let layout = Layout::ordered_dense(
            shape,
            len,
            &[condition.layout(), when_true.layout(), when_false.layout()],
        );
        condition.choose(
            &when_true,
            &when_false,
            layout,
            device,
            self.saved_version(),
        )
    }

    /// Chooses between a tensor and a scalar. The scalar has wrapped-scalar promotion.
    pub fn where_scalar_other(&self, when_true: &Self, when_false: ScalarValue) -> Result<Self> {
        let dtype = when_true.result_type_scalar(when_false);
        let scalar = checked_scalar(when_false, dtype, when_true.device())?;
        self.where_tensor(&when_true.to_dtype(dtype)?, &scalar)
    }

    /// Chooses between a scalar and a tensor. The scalar has wrapped-scalar promotion.
    pub fn where_scalar_self(&self, when_true: ScalarValue, when_false: &Self) -> Result<Self> {
        let dtype = when_false.result_type_scalar(when_true);
        let scalar = checked_scalar(when_true, dtype, when_false.device())?;
        self.where_tensor(&scalar, &when_false.to_dtype(dtype)?)
    }

    /// Chooses between two scalars at each condition position.
    pub fn where_scalar(&self, when_true: ScalarValue, when_false: ScalarValue) -> Result<Self> {
        let dtype = Self::result_type_scalars(when_true, when_false);
        let when_true = checked_scalar(when_true, dtype, self.device())?;
        let when_false = checked_scalar(when_false, dtype, self.device())?;
        self.where_tensor(&when_true, &when_false)
    }

    /// Returns the per-axis coordinates selected by the condition.
    pub fn where_indices(&self) -> Result<Vec<Self>> {
        self.nonzero_numpy()
    }

    /// Replaces broadcasted input positions selected by a boolean mask.
    pub fn masked_fill(&self, mask: &Self, value: ScalarValue) -> Result<Self> {
        mask.check_mask_dtype(false)?;
        let device = self.common_device(mask, true)?;
        check_meta_fill(device, self.dtype(), value.wrapped_dtype())?;
        let value = checked_scalar(value, self.dtype(), device)?;
        self.masked_fill_from(mask, &value, device)
    }

    /// Like scalar masked fill, with a rank-zero value that can receive gradients.
    pub fn masked_fill_tensor(&self, mask: &Self, value: &Self) -> Result<Self> {
        mask.check_mask_dtype(false)?;
        check_scalar_tensor(value)?;
        self.common_device(value, false)?;
        let device = self.common_device(mask, true)?;
        check_meta_fill(device, self.dtype(), value.dtype())?;
        if device == Device::Cpu {
            validate_scalar(value.item()?, self.dtype())?;
        }
        self.masked_fill_from(mask, &value.to_dtype(self.dtype())?, device)
    }

    /// Replaces positions selected by a mask without changing this tensor's shape.
    pub fn masked_fill_(&self, mask: &Self, value: ScalarValue) -> Result<()> {
        self.masked_fill_value_(mask, value, false)
    }

    pub fn masked_fill_tensor_(&self, mask: &Self, value: &Self) -> Result<()> {
        check_scalar_tensor(value)?;
        self.common_device(value, false)?;
        if self.is_meta() {
            check_meta_fill(Device::Meta, self.dtype(), value.dtype())?;
            mask.check_mask_dtype(false)?;
            return self.masked_fill_value_(mask, ScalarValue::Integer(0), value.requires_grad());
        }
        self.masked_fill_value_(mask, value.item()?, value.requires_grad())
    }

    /// Returns selected values of the broadcasted input in logical row-major order.
    pub fn masked_select(&self, mask: &Self) -> Result<Self> {
        self.common_device(mask, false)?;
        mask.check_mask_dtype(false)?;
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        if self.is_meta() {
            return Err(Error::NoData);
        }
        let expanded = self.expand(&signed_sizes(&shape)?)?;
        mask.with_mask(|condition| {
            let positions = condition.positions(expanded.layout());
            let saved = vec![self.saved_version(), mask.saved_version()];
            Ok(with_tensor!(
                &expanded,
                |input| input
                    .read_positions(
                        vec![positions.len()],
                        positions,
                        saved,
                        (self.dtype() == DType::C32).then_some(COMPLEX32_SCATTER),
                    )
                    .into(),
                meta | _input | unreachable!("CPU selection")
            ))
        })
    }

    /// Copies a flat prefix of source values into the true positions of a broadcasted mask.
    pub fn masked_scatter(&self, mask: &Self, source: &Self) -> Result<Self> {
        self.check_masked_scatter(mask, source)?;
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let len = numel(&shape)?;
        let layout = Layout::dense(shape, len);
        if self.is_meta() {
            return Ok(MetaTensor::operation(
                layout,
                self.dtype(),
                [self, source],
                vec![mask.saved_version()],
            )
            .into());
        }
        let expanded = self.expand(&signed_sizes(&layout.shape)?)?;
        expanded.masked_scatter_layout(mask, source, layout)
    }

    /// Scatters selected output gradients into a zero tensor shaped like the broadcasted input.
    pub fn masked_select_backward(&self, mask: &Self, gradient: &Self) -> Result<Self> {
        self.check_masked_scatter(mask, gradient)?;
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let len = numel(&shape)?;
        let expanded = self.layout().expanded(&signed_sizes(&shape)?)?;
        let output = if self.is_meta() || !expanded.is_non_overlapping_dense() {
            Layout::dense(shape, len)
        } else {
            expanded.preserved_dense()
        };
        if self.is_meta() {
            return Ok(MetaTensor::operation(
                output,
                self.dtype(),
                [gradient],
                vec![mask.saved_version()],
            )
            .into());
        }
        let zeros = Self::zeros(&output.shape, self.dtype(), self.device(), false)?;
        zeros.masked_scatter_layout(mask, gradient, output)
    }

    /// Collects scattered gradients and zero-pads them to the original source shape.
    pub fn masked_scatter_backward(&self, mask: &Self, source_shape: &[usize]) -> Result<Self> {
        self.common_device(mask, false)?;
        let len = numel(source_shape)?;
        if self.is_meta() {
            return Ok(MetaTensor::operation(
                Layout::dense(source_shape.to_vec(), len),
                self.dtype(),
                [self],
                vec![mask.saved_version()],
            )
            .into());
        }
        mask.check_mask_dtype(false)?;
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let expanded = self.expand(&signed_sizes(&shape)?)?;
        let selected: Self = mask.with_mask(|condition| {
            let positions = condition.positions(expanded.layout());
            let count = positions.len();
            if count > len {
                return Err(Error::InvalidArgument(
                    "source shape is too small for the selected gradients",
                ));
            }
            Ok(with_tensor!(
                &expanded,
                |input| input
                    .read_positions(
                        vec![count],
                        positions,
                        vec![mask.saved_version()],
                        (self.dtype() == DType::C32).then_some(COMPLEX32_SCATTER),
                    )
                    .into(),
                meta | _input | unreachable!("CPU backward")
            ))
        })?;
        let padding = len - selected.numel();
        if padding == 0 {
            selected.reshape(source_shape)
        } else {
            let zeros = Self::zeros(&[padding], self.dtype(), self.device(), false)?;
            Self::cat(&[selected, zeros], 0)?.reshape(source_shape)
        }
    }

    fn masked_scatter_layout(&self, mask: &Self, source: &Self, layout: Layout) -> Result<Self> {
        mask.with_mask(|condition| {
            let destination = condition.positions(&layout);
            check_scatter_length(&destination, source)?;
            let writes = IndexWrites {
                source: (0..destination.len()).collect(),
                destination,
                source_backward_error: None,
            };
            self.write_selection(
                source,
                writes,
                Write::Copy,
                vec![mask.saved_version()],
                layout,
            )
        })
    }

    /// Copies a flat prefix of source values into the true positions of a mask in-place.
    pub fn masked_scatter_(&self, mask: &Self, source: &Self) -> Result<()> {
        self.check_masked_scatter(mask, source)?;
        if let Self::Meta(input) = self {
            input.check_grad_for_write(source.requires_grad())?;
            return input.fill_();
        }
        check_inplace_mask_shape(self, mask)?;
        mask.with_mask(|mask| {
            let positions = mask.positions(self.layout());
            check_scatter_length(&positions, source)?;
            self.masked_scatter_cpu_(source, positions)
        })
    }

    /// Returns the coordinates of nonzero values in logical row-major order.
    pub fn nonzero(&self) -> Result<Self> {
        with_tensor!(
            self,
            |input| input.nonzero_coordinates(None).map(Self::from),
            meta | _input | Err(Error::NoData)
        )
    }

    pub fn argwhere(&self) -> Result<Self> {
        self.nonzero()
    }

    /// Returns one vector per input axis, treating a scalar as a length-one vector.
    pub fn nonzero_numpy(&self) -> Result<Vec<Self>> {
        if self.shape().is_empty() {
            self.unsqueeze(0)?.nonzero()?.unbind(1)
        } else {
            self.nonzero()?.unbind(1)
        }
    }

    /// Returns a fixed number of nonzero coordinates, padding or truncating rows.
    pub fn nonzero_static(&self, size: i64, fill_value: i64) -> Result<Self> {
        let size = usize::try_from(size)
            .map_err(|_| Error::InvalidArgument("nonzero_static requires a nonnegative size"))?;
        with_tensor!(
            self,
            |input| input
                .nonzero_coordinates(Some((size, fill_value)))
                .map(Self::from),
            meta | _input
                | Self::empty(&[size, self.shape().len()], DType::I64, Device::Meta, false)
        )
    }

    fn choose(
        &self,
        left: &Self,
        right: &Self,
        layout: Layout,
        device: Device,
        version: SavedVersion,
    ) -> Result<Self> {
        if device == Device::Meta {
            return Ok(
                MetaTensor::operation(layout, left.dtype(), [left, right], vec![version]).into(),
            );
        }
        self.with_mask(|mask| Ok(left.where_cpu(right, layout, mask, version)))
    }

    fn masked_fill_from(&self, mask: &Self, value: &Self, device: Device) -> Result<Self> {
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let len = numel(&shape)?;
        mask.choose(
            value,
            self,
            Layout::dense(shape, len),
            device,
            mask.saved_version(),
        )
    }

    fn masked_fill_value_(&self, mask: &Self, value: ScalarValue, source_grad: bool) -> Result<()> {
        self.common_device(mask, false)?;
        check_inplace_mask_shape(self, mask)?;
        if let Self::Meta(input) = self {
            input.check_grad_for_write(source_grad)?;
            return input.fill_();
        }
        mask.check_mask_dtype(false)?;
        validate_scalar(value, self.dtype())?;
        mask.with_mask(|mask| {
            with_tensor!(
                self,
                |input| input.fill_mask_(mask, TensorElement::from_scalar(value), source_grad),
                meta | _input | unreachable!("CPU masked fill")
            )
        })
    }

    fn check_masked_scatter(&self, mask: &Self, source: &Self) -> Result<()> {
        self.common_device(mask, false)?;
        self.common_device(source, false)?;
        mask.check_mask_dtype(self.is_meta())?;
        if self.dtype() != source.dtype() {
            return Err(Error::InvalidArgument(
                "source and destination dtypes must match",
            ));
        }
        if self.device() == Device::Cpu && self.dtype() == DType::C32 {
            return Err(Error::InvalidArgument(COMPLEX32_SCATTER));
        }
        Ok(())
    }

    fn check_mask_dtype(&self, allow_byte: bool) -> Result<()> {
        match self.dtype() {
            DType::Bool => Ok(()),
            DType::U8 if allow_byte => Ok(()),
            _ => Err(Error::InvalidArgument("mask must have boolean dtype")),
        }
    }

    fn with_mask<R>(&self, action: impl FnOnce(Mask<'_>) -> Result<R>) -> Result<R> {
        match self {
            Self::Bool(mask) => action(Mask::new(mask.shape(), &mask.data())),
            Self::Meta(_) => Err(Error::NoData),
            _ => Err(Error::InvalidArgument("mask must have boolean dtype")),
        }
    }
}

fn where_device(operands: [&TypedTensor; 3]) -> Result<Device> {
    if let Some(meta) = operands.into_iter().find(|operand| operand.is_meta()) {
        for operand in operands {
            meta.common_device(operand, true)?;
        }
        Ok(Device::Meta)
    } else {
        Ok(Device::Cpu)
    }
}

fn mask_shape(mask: &TypedTensor, left: &TypedTensor, right: &TypedTensor) -> Result<Vec<usize>> {
    broadcast_shape(mask.shape(), &broadcast_shape(left.shape(), right.shape())?)
}

fn check_inplace_mask_shape(input: &TypedTensor, mask: &TypedTensor) -> Result<()> {
    if broadcast_shape(input.shape(), mask.shape())? != input.shape() {
        return Err(Error::InvalidArgument(
            "in-place broadcasting cannot change the destination shape",
        ));
    }
    Ok(())
}

fn check_scatter_length(positions: &[usize], source: &TypedTensor) -> Result<()> {
    if positions.len() > source.numel() {
        return Err(Error::InvalidArgument(
            "source is shorter than the number of selected values",
        ));
    }
    Ok(())
}

fn checked_scalar(value: ScalarValue, dtype: DType, device: Device) -> Result<TypedTensor> {
    if device == Device::Cpu {
        validate_scalar(value, dtype)?;
    }
    TypedTensor::full(&[], value, dtype, device, false)
}

fn check_scalar_tensor(tensor: &TypedTensor) -> Result<()> {
    if tensor.shape().is_empty() {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "masked fill value must be a rank-zero tensor",
        ))
    }
}

fn check_meta_fill(device: Device, dtype: DType, value_dtype: DType) -> Result<()> {
    if device == Device::Meta && value_dtype.is_complex() && !dtype.is_complex() {
        return Err(Error::InvalidArgument(
            "masked fill cannot convert a complex value to a real dtype",
        ));
    }
    Ok(())
}
