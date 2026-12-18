use crate::{
    enable_grad, is_grad_enabled, DType, Device, Error, Result, ScalarValue, TensorElement,
};

use super::{integer_binary_scaled, selection::validate_scalar, Binary, MetaTensor, TypedTensor};

const OUT_GRAD: &str = "functions with out=... arguments don't support automatic differentiation";

impl TypedTensor {
    /// Logical row-major values. Meta tensors have no CPU data.
    pub fn scalars(&self) -> Result<Vec<ScalarValue>> {
        with_tensor!(
            self,
            |input| Ok(input.data().iter().map(|value| value.to_scalar()).collect()),
            meta | _input | Err(Error::NoData)
        )
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Meta(left), Self::Meta(right)) => left.shares_storage(right),
            (Self::Meta(_), _) | (_, Self::Meta(_)) => false,
            _ => self.cpu_allocation_id() == other.cpu_allocation_id(),
        }
    }

    /// Adds a tensor with `alpha` scaling and PyTorch's tensor promotion rules.
    pub fn add_scaled(&self, other: &Self, alpha: ScalarValue) -> Result<Self> {
        let dtype = self.result_type(other);
        check_alpha(alpha, dtype)?;
        if alpha == ScalarValue::Integer(1) {
            return self.add(other);
        }
        if self.common_device(other, true)? == Device::Meta {
            return Ok(
                Self::from(MetaTensor::binary(self, other, dtype, Binary::Add)?)
                    .add_gradient(self, other, alpha),
            );
        }
        macro_rules! integers {
            ($left:expr, $right:expr) => {
                integer_binary_scaled(&$left, &$right, Binary::Add, alpha.integer()).map(Self::from)
            };
        }
        let output = match (self.to_dtype(dtype)?, other.to_dtype(dtype)?) {
            (Self::Bool(a), Self::Bool(b)) => integers!(a, b),
            (Self::U8(a), Self::U8(b)) => integers!(a, b),
            (Self::I8(a), Self::I8(b)) => integers!(a, b),
            (Self::I16(a), Self::I16(b)) => integers!(a, b),
            (Self::I32(a), Self::I32(b)) => integers!(a, b),
            (Self::I64(a), Self::I64(b)) => integers!(a, b),
            (Self::F16(a), Self::F16(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::BF16(a), Self::BF16(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::F32(a), Self::F32(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::F64(a), Self::F64(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::C32(a), Self::C32(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::C64(a), Self::C64(b)) => a.add_scaled(&b, alpha).map(Self::from),
            (Self::C128(a), Self::C128(b)) => a.add_scaled(&b, alpha).map(Self::from),
            _ => unreachable!("both operands have the promoted CPU dtype"),
        }?;
        Ok(output.add_gradient(self, other, alpha))
    }

    pub fn sub_scaled(&self, other: &Self, alpha: ScalarValue) -> Result<Self> {
        let device = self.common_device(other, true)?;
        let dtype = self.result_type(other);
        if device == Device::Cpu && (self.dtype() == DType::Bool || other.dtype() == DType::Bool) {
            return Err(Error::InvalidArgument(
                "subtraction does not support boolean tensors",
            ));
        }
        if device == Device::Cpu || !matches!(alpha, ScalarValue::Bool(_)) {
            check_alpha_kind(alpha, dtype)?;
        }
        let negated = match alpha {
            ScalarValue::Bool(value) => ScalarValue::Integer(-i64::from(value)),
            ScalarValue::Integer(value) => ScalarValue::Integer(value.wrapping_neg()),
            ScalarValue::Float(value) => ScalarValue::Float(-value),
            ScalarValue::Complex { re, im } => ScalarValue::Complex { re: -re, im: -im },
        };
        if device == Device::Meta {
            let result = MetaTensor::binary(self, other, dtype, Binary::Sub)?;
            return Ok(Self::from(result).add_gradient(self, other, negated));
        }
        // ATen evaluates subtraction with the negated scale, including its bounds check.
        self.add_scaled(other, negated)
    }

    pub fn sub_scalar(&self, other: ScalarValue, alpha: ScalarValue) -> Result<Self> {
        if !self.is_meta() && matches!(other, ScalarValue::Bool(_)) {
            return Err(Error::InvalidArgument(
                "subtraction does not support boolean scalars",
            ));
        }
        self.sub_scaled(&self.add_scalar_operand(other)?, alpha)
    }

    /// Adds a wrapped scalar, with promotion based on both scalar category and tensor rank.
    pub fn add_scalar(&self, other: ScalarValue, alpha: ScalarValue) -> Result<Self> {
        self.add_scaled(&self.add_scalar_operand(other)?, alpha)
    }

    pub fn add_scalar_(&self, other: ScalarValue, alpha: ScalarValue) -> Result<()> {
        self.add_scaled_(&self.add_scalar_operand(other)?, alpha)
    }

    pub fn add_scalar_out(
        &self,
        other: ScalarValue,
        alpha: ScalarValue,
        output: &mut Self,
    ) -> Result<()> {
        self.add_scaled_out(&self.add_scalar_operand(other)?, alpha, output)
    }

    pub(super) fn add_scalar_operand(&self, other: ScalarValue) -> Result<Self> {
        let dtype = self.result_type_scalar(other);
        validate_scalar(other, dtype)?;
        Self::full(&[], other, dtype, self.device(), false)
    }

    pub fn add_scaled_(&self, other: &Self, alpha: ScalarValue) -> Result<()> {
        self.check_pointwise_write(other)?;
        check_cast(self.result_type(other), self.dtype())?;
        self.store_pointwise(&self.add_scaled(other, alpha)?)
    }

    /// Writes the sum into the output, resizing its layout and reusing its storage when needed.
    pub fn add_scaled_out(
        &self,
        other: &Self,
        alpha: ScalarValue,
        output: &mut Self,
    ) -> Result<()> {
        output.check_out([self, other])?;
        check_cast(self.result_type(other), output.dtype())?;
        output.write_out(&self.add_scaled(other, alpha)?)
    }

    pub fn sum_out(&self, dtype: Option<DType>, output: &mut Self) -> Result<()> {
        output.check_out([self])?;
        output.write_exact_out(&self.sum_dims(None, false, dtype)?)
    }

    pub fn sum_dims_out(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
        output: &mut Self,
    ) -> Result<()> {
        output.check_out([self])?;
        let result = self.sum_dims(dims, keepdim, dtype.or(Some(output.dtype())))?;
        output.write_exact_out(&result)
    }

    pub fn matmul_out(&self, other: &Self, output: &mut Self) -> Result<()> {
        output.check_out([self, other])?;
        output.write_exact_out(&self.matmul(other)?)
    }

    pub fn copy_(&self, source: &Self) -> Result<()> {
        if self.is_meta() {
            if super::broadcast_shape(self.shape(), source.shape())? != self.shape() {
                return Err(Error::InvalidArgument(
                    "copy_ cannot change the destination shape",
                ));
            }
            let Self::Meta(target) = self else {
                unreachable!()
            };
            target
                .check_grad_for_write(source.requires_grad() && self.dtype().is_differentiable())?;
            return target.fill_();
        }
        self.common_device(source, false)?;
        if self.dtype() != source.dtype() {
            self.check_pointwise_write(source)?;
        }
        self.copy_cpu_(&source.to_dtype(self.dtype())?)
    }

    pub fn transpose_(&mut self, first: isize, second: isize) -> Result<()> {
        let tracked = self.requires_grad();
        let recording = is_grad_enabled();
        if tracked && recording {
            let base = match self {
                Self::Meta(input) => input.mutation_base()?.into(),
                _ => self.mutation_base()?,
            };
            if base.requires_grad() && base.is_leaf() {
                return Err(Error::InvalidArgument(
                    "in-place transpose on a trainable leaf or its view requires no_grad",
                ));
            }
        }
        let view = with_tensor!(
            &*self,
            |input| input.0.view.is_some(),
            meta | input | input.is_view()
        );
        let mut updated = if tracked && view && !recording {
            enable_grad(|| self.transpose(first, second))?
        } else {
            self.transpose(first, second)?
        };
        with_tensor!(
            self,
            |input| input.0.storage.bump_version(),
            meta | input | input.bump_version()
        )?;
        if tracked && !view && !recording {
            let layout = updated.layout().clone();
            let shape_error = (updated.shape() != self.shape())
                .then_some(super::super::autograd::INVALID_GRADIENT_SHAPE);
            updated = match &*self {
                Self::Meta(input) => Self::from(input.transpose_without_grad(layout)),
                input if input.is_leaf() => with_tensor!(
                    input,
                    |tensor| Self::from(tensor.transposed_leaf(layout)),
                    meta | _input | unreachable!("handled Meta above")
                ),
                _ => {
                    let output = updated.with_cpu_history(self, shape_error);
                    if shape_error.is_none() {
                        output.unary_gradient(self, |g| Ok(g.clone()))
                    } else {
                        output
                    }
                }
            };
        }
        *self = updated;
        Ok(())
    }

    fn check_out<const N: usize>(&self, inputs: [&Self; N]) -> Result<()> {
        if is_grad_enabled()
            && (self.requires_grad() || inputs.iter().any(|input| input.requires_grad()))
        {
            return Err(Error::InvalidArgument(OUT_GRAD));
        }
        if !self.is_meta() {
            with_tensor!(
                self,
                |input| input.check_write_layout(),
                meta | _input | Ok(())
            )?;
            for input in inputs {
                self.check_overlap(input, true)?;
            }
        }
        Ok(())
    }

    fn write_exact_out(&mut self, result: &Self) -> Result<()> {
        if self.dtype() != result.dtype() {
            return Err(Error::InvalidArgument(
                "out= destination must have the result dtype",
            ));
        }
        self.write_out(result)
    }

    fn write_out(&mut self, result: &Self) -> Result<()> {
        self.common_device(result, false)?;
        let result = result.to_dtype(self.dtype())?;
        if self.shape() == result.shape() {
            return self.store_pointwise(&result);
        }
        if self.requires_grad() {
            return Err(Error::InvalidArgument(
                "cannot resize a tensor that requires grad",
            ));
        }
        let mut layout = result.layout().preserved_dense();
        layout.offset = self.storage_offset();
        layout.conjugated = self.is_conj();
        layout.negated = self.layout().negated;
        let updated = with_tensor!(
            &*self,
            |input| {
                let span =
                    super::strided_span(&layout.shape, &layout.strides, layout.offset, layout.len)?;
                span.checked_mul(self.dtype().item_size())
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                    .ok_or(Error::ShapeOverflow)?;
                input
                    .0
                    .storage
                    .grow(span, TensorElement::from_scalar(ScalarValue::Integer(0)))?;
                Self::from(super::CpuTensor::storage_node(
                    input.0.storage.clone(),
                    layout,
                    false,
                    None,
                    Vec::new(),
                ))
            },
            meta | input | Self::from(input.resized_output(layout))
        );
        updated.store_pointwise(&result)?;
        *self = updated;
        Ok(())
    }
}

fn check_cast(from: DType, to: DType) -> Result<()> {
    if !from.can_cast(to) {
        return Err(Error::OutputCast { from, to });
    }
    Ok(())
}

fn check_alpha(alpha: ScalarValue, dtype: DType) -> Result<()> {
    check_alpha_kind(alpha, dtype)?;
    validate_scalar(alpha, dtype)
}

fn check_alpha_kind(alpha: ScalarValue, dtype: DType) -> Result<()> {
    match alpha {
        ScalarValue::Bool(_) if dtype != DType::Bool => Err(Error::InvalidArgument(
            "Boolean alpha only supported for Boolean results.",
        )),
        ScalarValue::Float(_) | ScalarValue::Complex { .. } if !dtype.is_differentiable() => {
            Err(Error::InvalidArgument(
                "For integral input tensors, argument alpha must not be a floating point number.",
            ))
        }
        ScalarValue::Complex { .. } if !dtype.is_complex() => Err(Error::InvalidArgument(
            "For non-complex input tensors, argument alpha must not be a complex number.",
        )),
        _ => Ok(()),
    }
}
