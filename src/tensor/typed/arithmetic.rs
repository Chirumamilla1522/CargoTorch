use crate::{is_grad_enabled, DType, Device, DivisionRounding, Error, Result, ScalarValue};

use crate::tensor::{arithmetic::Arithmetic, layout::Layout, Binary, MetaTensor};

use super::{selection::signed_sizes, TypedTensor};

macro_rules! binary_arithmetic {
    ($($tensor:ident, $scalar:ident, $inplace:ident, $scalar_inplace:ident => $op:ident),+ $(,)?) => {
        $(
            pub fn $tensor(&self, other: &Self) -> Result<Self> {
                self.arithmetic_elementwise(other, Arithmetic::$op, None)
            }

            pub fn $scalar(&self, other: ScalarValue) -> Result<Self> {
                self.arithmetic_elementwise(&self.wrapped_pointwise_scalar(other)?, Arithmetic::$op, Some(other))
            }

            pub fn $inplace(&self, other: &Self) -> Result<()> {
                self.arithmetic_inplace(other, || self.$tensor(other))
            }

            pub fn $scalar_inplace(&self, other: ScalarValue) -> Result<()> {
                let scalar = self.wrapped_pointwise_scalar(other)?;
                self.arithmetic_inplace(&scalar, || self.arithmetic_elementwise(&scalar, Arithmetic::$op, Some(other)))
            }
        )+
    };
}

impl TypedTensor {
    binary_arithmetic!(
        floor_divide, floor_divide_scalar, floor_divide_, floor_divide_scalar_ => FloorDivide,
        remainder, remainder_scalar, remainder_, remainder_scalar_ => Remainder,
        fmod, fmod_scalar, fmod_, fmod_scalar_ => Fmod,
        copysign, copysign_scalar, copysign_, copysign_scalar_ => CopySign,
    );

    /// Computes the elementwise minimum, propagating NaNs.
    pub fn minimum(&self, other: &Self) -> Result<Self> {
        self.arithmetic_elementwise(other, Arithmetic::Minimum, None)
    }

    /// Computes the elementwise maximum, propagating NaNs.
    pub fn maximum(&self, other: &Self) -> Result<Self> {
        self.arithmetic_elementwise(other, Arithmetic::Maximum, None)
    }

    /// Computes the elementwise minimum, preferring the non-NaN operand.
    pub fn fmin(&self, other: &Self) -> Result<Self> {
        self.arithmetic_elementwise(other, Arithmetic::Fmin, None)
    }

    /// Computes the elementwise maximum, preferring the non-NaN operand.
    pub fn fmax(&self, other: &Self) -> Result<Self> {
        self.arithmetic_elementwise(other, Arithmetic::Fmax, None)
    }

    /// Uses the scalar as dividend and the tensor as divisor.
    pub fn remainder_from(&self, left: ScalarValue) -> Result<Self> {
        self.wrapped_pointwise_scalar(left)?.arithmetic_elementwise(
            self,
            Arithmetic::RemainderFrom,
            None,
        )
    }

    pub fn div_scalar(&self, other: ScalarValue) -> Result<Self> {
        self.binary_with_scalar(
            &self.wrapped_pointwise_scalar(other)?,
            Binary::Div,
            Some(other),
        )
    }

    pub fn div_(&self, other: &Self) -> Result<()> {
        self.arithmetic_inplace(other, || self.div(other))
    }

    pub fn div_scalar_(&self, other: ScalarValue) -> Result<()> {
        let scalar = self.wrapped_pointwise_scalar(other)?;
        self.arithmetic_inplace(&scalar, || {
            self.binary_with_scalar(&scalar, Binary::Div, Some(other))
        })
    }

    /// Divides with the selected rounding mode, preserving the promoted integral dtype for rounded division.
    pub fn div_mode(&self, other: &Self, rounding: DivisionRounding) -> Result<Self> {
        if rounding == DivisionRounding::True {
            self.div(other)
        } else {
            self.arithmetic_elementwise(other, Arithmetic::Rounded(rounding), None)
        }
    }

    pub fn div_scalar_mode(&self, other: ScalarValue, rounding: DivisionRounding) -> Result<Self> {
        let scalar = self.wrapped_pointwise_scalar(other)?;
        if rounding == DivisionRounding::True {
            self.binary_with_scalar(&scalar, Binary::Div, Some(other))
        } else {
            self.arithmetic_elementwise(&scalar, Arithmetic::Rounded(rounding), Some(other))
        }
    }

    pub fn div_mode_(&self, other: &Self, rounding: DivisionRounding) -> Result<()> {
        self.arithmetic_inplace(other, || self.div_mode(other, rounding))
    }

    pub fn div_scalar_mode_(&self, other: ScalarValue, rounding: DivisionRounding) -> Result<()> {
        let scalar = self.wrapped_pointwise_scalar(other)?;
        self.arithmetic_inplace(&scalar, || {
            if rounding == DivisionRounding::True {
                self.binary_with_scalar(&scalar, Binary::Div, Some(other))
            } else {
                self.arithmetic_elementwise(&scalar, Arithmetic::Rounded(rounding), Some(other))
            }
        })
    }

    /// Negates numeric elements, retaining the dtype.
    pub fn neg(&self) -> Result<Self> {
        if self.dtype() == DType::Bool {
            return Err(Error::InvalidArgument("negation requires a numeric dtype"));
        }
        let (shape, len) = (self.shape().to_vec(), self.numel());
        Ok(with_tensor!(
            self,
            |input| input
                .negated_tensor(Layout::iterator_dense(shape, len, &[self.layout()]))
                .into(),
            meta | _input
                | MetaTensor::operation(
                    Layout::ordered_dense(shape, len, &[self.layout()]),
                    self.dtype(),
                    [self],
                    Vec::new()
                )
                .into()
        ))
    }

    pub fn neg_(&self) -> Result<()> {
        self.arithmetic_inplace(self, || self.neg())
    }

    /// Returns an alias of a numeric tensor.
    pub fn positive(&self) -> Result<Self> {
        if self.dtype() == DType::Bool {
            return Err(Error::InvalidArgument(
                "unary plus requires a numeric dtype",
            ));
        }
        Ok(self.clone())
    }

    fn arithmetic_elementwise(
        &self,
        other: &Self,
        op: Arithmetic,
        scalar: Option<ScalarValue>,
    ) -> Result<Self> {
        let device = self.common_device(other, true)?;
        let mut dtype = self.result_type(other);
        if op == Arithmetic::CopySign && !dtype.is_differentiable() {
            dtype = DType::F32;
        }
        let floor = matches!(
            op,
            Arithmetic::Rounded(DivisionRounding::Floor) | Arithmetic::FloorDivide
        );
        let unsupported = dtype.is_complex() || (dtype == DType::Bool && !op.is_extremum());
        if unsupported && (device == Device::Cpu || floor) {
            return Err(Error::InvalidArgument(
                "arithmetic operation does not support the promoted dtype",
            ));
        }
        if dtype.is_complex()
            && !matches!(op, Arithmetic::Rounded(_))
            && is_grad_enabled()
            && (self.requires_grad() || other.requires_grad())
        {
            return Err(Error::InvalidArgument(
                "arithmetic operation does not support complex autograd",
            ));
        }
        let saved = [self.saved_version(), other.saved_version()];
        let (left, right) = (self.to_dtype(dtype)?, other.to_dtype(dtype)?);
        let mut layout = left.pointwise_layout(&right, dtype)?;
        if device == Device::Meta {
            if op == Arithmetic::CopySign {
                self.common_device(other, false)?;
            }
            if floor && !self.is_meta() {
                return Err(Error::DeviceMismatch {
                    left: self.device(),
                    right: other.device(),
                });
            }
            if (floor && dtype.is_floating_point() || op == Arithmetic::CopySign)
                && scalar.is_none()
            {
                // Both Meta decompositions form the final where mask from
                // the broadcasted right operand.
                let mask = right.layout().expanded(&signed_sizes(&layout.shape)?)?;
                layout = Layout::ordered_dense(layout.shape, layout.len, &[&mask]);
            }
            let versions = if op == Arithmetic::CopySign && self.requires_grad() {
                op.saved(false, &saved)
            } else if other.requires_grad() {
                op.saved(true, &saved)
            } else if self.requires_grad() {
                op.saved(false, &saved)
            } else {
                Vec::new()
            };
            let output = MetaTensor::operation(layout, dtype, [self, other], versions);
            return Ok(if op == Arithmetic::CopySign && self.requires_grad() {
                output.saving_output().into()
            } else if let Some(message) = op.backward_error() {
                output.with_backward_error(message).into()
            } else {
                output.into()
            });
        }
        let right_scalar = other.reduced_scalar_precision(dtype, scalar)?;
        Self::arithmetic_cpu(left, right, layout, op, right_scalar, saved)
    }

    fn arithmetic_cpu(
        left: Self,
        right: Self,
        layout: Layout,
        op: Arithmetic,
        right_scalar: Option<f64>,
        saved: [super::super::SavedVersion; 2],
    ) -> Result<Self> {
        match (left, right) {
            (Self::F16(a), Self::F16(b)) => Ok(a
                .float_arithmetic(&b, layout, op, right_scalar, saved)?
                .into()),
            (Self::BF16(a), Self::BF16(b)) => Ok(a
                .float_arithmetic(&b, layout, op, right_scalar, saved)?
                .into()),
            (Self::F32(a), Self::F32(b)) => Ok(a
                .float_arithmetic(&b, layout, op, right_scalar, saved)?
                .into()),
            (Self::F64(a), Self::F64(b)) => Ok(a
                .float_arithmetic(&b, layout, op, right_scalar, saved)?
                .into()),
            (Self::Bool(a), Self::Bool(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            (Self::U8(a), Self::U8(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            (Self::I8(a), Self::I8(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            (Self::I16(a), Self::I16(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            (Self::I32(a), Self::I32(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            (Self::I64(a), Self::I64(b)) => Ok(a.integer_arithmetic(&b, layout, op)?.into()),
            _ => unreachable!("validated CPU arithmetic dtype"),
        }
    }

    pub(super) fn arithmetic_inplace(
        &self,
        other: &Self,
        evaluate: impl FnOnce() -> Result<Self>,
    ) -> Result<()> {
        self.check_pointwise_write(other)?;
        let result = evaluate()?;
        if !result.dtype().can_cast(self.dtype()) {
            return Err(Error::InvalidArgument(
                "cannot cast the arithmetic result to the destination dtype",
            ));
        }
        self.store_pointwise(&result)
    }
}
