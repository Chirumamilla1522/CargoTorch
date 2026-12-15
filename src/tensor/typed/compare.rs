use crate::{no_grad, numel, DType, Device, Error, Result, ScalarValue};

use crate::tensor::{
    broadcast_shape,
    compare::{Bitwise, Check, Closeness, Predicate},
    layout::Layout,
    MetaTensor,
};

use super::TypedTensor;

macro_rules! comparison_methods {
    ($($tensor:ident, $scalar:ident, $inplace:ident, $scalar_inplace:ident => $op:ident),+ $(,)?) => {
        $(
            pub fn $tensor(&self, other: &Self) -> Result<Self> {
                self.predicate(other, Predicate::$op)
            }

            pub fn $scalar(&self, other: ScalarValue) -> Result<Self> {
                self.$tensor(&self.wrapped_pointwise_scalar(other)?)
            }

            pub fn $inplace(&self, other: &Self) -> Result<()> {
                self.predicate_inplace(other, Predicate::$op)
            }

            pub fn $scalar_inplace(&self, other: ScalarValue) -> Result<()> {
                self.$inplace(&self.wrapped_pointwise_scalar(other)?)
            }
        )+
    };
}

macro_rules! logical_methods {
    ($($op:ident => $tensor:ident, $inplace:ident),+ $(,)?) => {
        $(
            pub fn $tensor(&self, other: &Self) -> Result<Self> {
                self.predicate(other, Predicate::$op)
            }

            pub fn $inplace(&self, other: &Self) -> Result<()> {
                self.predicate_inplace(other, Predicate::$op)
            }
        )+
    };
}

macro_rules! bitwise_methods {
    ($($tensor:ident, $scalar:ident, $inplace:ident, $scalar_inplace:ident => $op:ident),+ $(,)?) => {
        $(
            pub fn $tensor(&self, other: &Self) -> Result<Self> {
                self.bitwise(other, Bitwise::$op)
            }

            pub fn $scalar(&self, other: ScalarValue) -> Result<Self> {
                self.$tensor(&self.wrapped_pointwise_scalar(other)?)
            }

            pub fn $inplace(&self, other: &Self) -> Result<()> {
                self.bitwise_inplace(other, Bitwise::$op)
            }

            pub fn $scalar_inplace(&self, other: ScalarValue) -> Result<()> {
                self.$inplace(&self.wrapped_pointwise_scalar(other)?)
            }
        )+
    };
}

macro_rules! classification_methods {
    ($($name:ident => $check:ident),+ $(,)?) => {
        $(
            pub fn $name(&self) -> Result<Self> {
                self.classify(Check::$check)
            }
        )+
    };
}

impl TypedTensor {
    comparison_methods!(
        eq, eq_scalar, eq_, eq_scalar_ => Eq,
        ne, ne_scalar, ne_, ne_scalar_ => Ne,
        lt, lt_scalar, lt_, lt_scalar_ => Lt,
        le, le_scalar, le_, le_scalar_ => Le,
        gt, gt_scalar, gt_, gt_scalar_ => Gt,
        ge, ge_scalar, ge_, ge_scalar_ => Ge,
    );

    logical_methods!(
        And => logical_and, logical_and_,
        Or => logical_or, logical_or_,
        Xor => logical_xor, logical_xor_,
    );

    bitwise_methods!(
        bitwise_and, bitwise_and_scalar, bitwise_and_, bitwise_and_scalar_ => And,
        bitwise_or, bitwise_or_scalar, bitwise_or_, bitwise_or_scalar_ => Or,
        bitwise_xor, bitwise_xor_scalar, bitwise_xor_, bitwise_xor_scalar_ => Xor,
        bitwise_left_shift, bitwise_left_shift_scalar, bitwise_left_shift_, bitwise_left_shift_scalar_ => LeftShift,
        bitwise_right_shift, bitwise_right_shift_scalar, bitwise_right_shift_, bitwise_right_shift_scalar_ => RightShift,
    );

    classification_methods!(
        logical_not => LogicalNot,
        isnan => Nan,
        isinf => Infinite,
        isfinite => Finite,
        isposinf => PositiveInfinity,
        isneginf => NegativeInfinity,
        signbit => SignBit,
        isreal => Real,
    );

    pub fn logical_not_(&self) -> Result<()> {
        self.check_pointwise_write(self)?;
        let result = self.logical_not()?;
        self.store_pointwise(&result)
    }

    pub fn bitwise_not(&self) -> Result<Self> {
        if !self.is_meta() && self.dtype().is_differentiable() {
            return Err(Error::InvalidArgument(
                "CPU bitwise_not requires an integral or boolean tensor",
            ));
        }
        let layout = self.unary_predicate_layout();
        Ok(with_tensor!(
            self,
            |input| input.bitwise_not_cpu(layout).into(),
            meta | input | Self::from(MetaTensor::leaf(layout, input.dtype(), false))
        ))
    }

    pub fn bitwise_not_(&self) -> Result<()> {
        self.check_pointwise_write(self)?;
        let result = self.bitwise_not()?;
        self.store_pointwise(&result)
    }

    /// Shifts a wrapped scalar left by the corresponding tensor values.
    pub fn bitwise_left_shift_from(&self, value: ScalarValue) -> Result<Self> {
        self.wrapped_pointwise_scalar(value)?
            .bitwise_left_shift(self)
    }

    /// Shifts a wrapped scalar right by the corresponding tensor values.
    pub fn bitwise_right_shift_from(&self, value: ScalarValue) -> Result<Self> {
        self.wrapped_pointwise_scalar(value)?
            .bitwise_right_shift(self)
    }

    /// Tests elementwise closeness using the other operand as the relative scale.
    pub fn isclose(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<Self> {
        if self.dtype() != other.dtype() {
            return Err(Error::InvalidArgument(
                "isclose requires matching input dtypes",
            ));
        }
        if !(rtol >= 0. && atol >= 0.) {
            return Err(Error::InvalidArgument(
                "isclose requires nonnegative tolerances",
            ));
        }
        self.predicate(
            other,
            Predicate::Close(Closeness {
                rtol,
                atol,
                equal_nan,
            }),
        )
    }

    /// Reports whether every pair of broadcasted elements is close.
    pub fn allclose(&self, other: &Self, rtol: f64, atol: f64, equal_nan: bool) -> Result<bool> {
        all_mask_values(self.isclose(other, rtol, atol, equal_nan)?)
    }

    /// Reports whether the shapes match and all corresponding CPU elements compare equal.
    pub fn equal(&self, other: &Self) -> Result<bool> {
        self.common_device(other, false)?;
        if self.is_meta() {
            return Err(Error::NoData);
        }
        if !self.is_same_size(other) {
            return Ok(false);
        }
        if self.result_type(other) == DType::C32 {
            return Err(Error::InvalidArgument(
                "CPU equal does not support complex32",
            ));
        }
        all_mask_values(self.eq(other)?)
    }

    /// Reports whether the tensors have equal shapes.
    pub fn is_same_size(&self, other: &Self) -> bool {
        self.shape() == other.shape()
    }

    /// Reads the truth value of a tensor with exactly one element.
    pub fn is_nonzero(&self) -> Result<bool> {
        crate::check_length(1, self.numel())?;
        with_tensor!(
            self,
            |input| Ok(input.single_nonzero_cpu()),
            meta | _input | Err(Error::NoData)
        )
    }

    pub(super) fn wrapped_pointwise_scalar(&self, value: ScalarValue) -> Result<Self> {
        let dtype = self.result_type_scalar(value);
        Self::full(&[], value, dtype, self.device(), false)
    }

    fn predicate(&self, other: &Self, op: Predicate) -> Result<Self> {
        let device = self.common_device(other, true)?;
        let dtype = self.result_type(other);
        if device == Device::Cpu
            && ((op.is_ordered() && dtype.is_complex()) || (op.is_logical() && dtype == DType::C32))
        {
            return Err(Error::InvalidArgument(
                "CPU comparison does not support this complex dtype",
            ));
        }
        let (left, right, layout) = self.pointwise_operands(other, dtype, DType::Bool)?;
        if device == Device::Meta {
            Ok(MetaTensor::leaf(layout, DType::Bool, false).into())
        } else {
            Ok(left.predicate_cpu(&right, layout, op))
        }
    }

    fn classify(&self, check: Check) -> Result<Self> {
        let dtype = self.dtype();
        if (dtype.is_complex()
            && matches!(check, Check::PositiveInfinity | Check::NegativeInfinity))
            || (!self.is_meta() && dtype.is_complex() && matches!(check, Check::SignBit))
            || (!self.is_meta() && dtype == DType::C32 && matches!(check, Check::LogicalNot))
        {
            return Err(Error::InvalidArgument(
                "classification does not support this complex dtype",
            ));
        }
        let layout = self.classification_layout(check)?;
        Ok(with_tensor!(
            self,
            |input| Self::Bool(input.check_cpu(layout, check)),
            meta | _input | Self::from(MetaTensor::leaf(layout, DType::Bool, false))
        ))
    }

    fn unary_predicate_layout(&self) -> Layout {
        let (shape, len) = (self.shape().to_vec(), self.numel());
        if self.is_meta() {
            Layout::ordered_dense(shape, len, &[self.layout()])
        } else {
            Layout::iterator_dense(shape, len, &[self.layout()])
        }
    }

    fn classification_layout(&self, check: Check) -> Result<Layout> {
        let (shape, len) = (self.shape().to_vec(), self.numel());
        let dtype = self.dtype();
        if dtype.is_complex() && matches!(check, Check::Real) {
            let component = no_grad(|| self.real())?;
            let unit = Layout::dense(Vec::new(), 1);
            let inputs = &[component.layout(), &unit];
            return Ok(if self.is_meta() {
                Layout::ordered_dense(shape, len, inputs)
            } else {
                Layout::iterator_dense(shape, len, inputs)
            });
        }
        if self.is_meta() {
            return Ok(self.unary_predicate_layout());
        }
        if matches!(check, Check::Real)
            || (!dtype.is_differentiable() && matches!(check, Check::Infinite | Check::Finite))
        {
            return Ok(self.layout().preserved_dense());
        }
        if matches!(check, Check::Infinite | Check::Finite) {
            let component = if dtype.is_complex() {
                no_grad(|| self.real())?
            } else {
                self.clone()
            };
            // ATen compares the absolute value of the real components to infinity.
            let direct = component.unary_predicate_layout();
            let unit = Layout::dense(Vec::new(), 1);
            let infinity = Layout::iterator_dense(shape.clone(), len, &[&direct, &unit]);
            let output = if matches!(check, Check::Finite) {
                Layout::iterator_dense(shape, len, &[&direct, &infinity])
            } else {
                infinity
            };
            return Ok(output);
        }
        Ok(self.unary_predicate_layout())
    }

    fn bitwise(&self, other: &Self, op: Bitwise) -> Result<Self> {
        let device = self.common_device(other, true)?;
        let dtype = self.result_type(other);
        if device == Device::Cpu
            && (dtype.is_differentiable() || (op.is_shift() && dtype == DType::Bool))
        {
            return Err(Error::InvalidArgument(
                "CPU bitwise operation does not support the promoted dtype",
            ));
        }
        let (left, right, layout) = self.pointwise_operands(other, dtype, dtype)?;
        if device == Device::Meta {
            Ok(MetaTensor::leaf(layout, dtype, false).into())
        } else {
            Ok(left.bitwise_binary_cpu(&right, layout, op))
        }
    }

    fn pointwise_operands(
        &self,
        other: &Self,
        dtype: DType,
        output_dtype: DType,
    ) -> Result<(Self, Self, Layout)> {
        let (left, right) = no_grad(|| Ok((self.to_dtype(dtype)?, other.to_dtype(dtype)?)))?;
        let layout = left.pointwise_layout(&right, output_dtype)?;
        Ok((left, right, layout))
    }

    pub(super) fn pointwise_layout(&self, other: &Self, output_dtype: DType) -> Result<Layout> {
        let shape = broadcast_shape(self.shape(), other.shape())?;
        let len = numel(&shape)?;
        len.checked_mul(output_dtype.item_size())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::ShapeOverflow)?;
        let operands = &[self.layout(), other.layout()];
        Ok(if self.is_meta() || other.is_meta() {
            Layout::ordered_dense(shape, len, operands)
        } else {
            Layout::iterator_dense(shape, len, operands)
        })
    }

    fn predicate_inplace(&self, other: &Self, op: Predicate) -> Result<()> {
        self.check_pointwise_write(other)?;
        let result = self.predicate(other, op)?;
        self.store_pointwise(&result)
    }

    fn bitwise_inplace(&self, other: &Self, op: Bitwise) -> Result<()> {
        self.check_pointwise_write(other)?;
        if !self.result_type(other).can_cast(self.dtype()) {
            return Err(Error::InvalidArgument(
                "cannot cast the bitwise result to the destination dtype",
            ));
        }
        let result = self.bitwise(other, op)?;
        self.store_pointwise(&result)
    }

    pub(super) fn check_pointwise_write(&self, other: &Self) -> Result<()> {
        let device = self.common_device(other, true)?;
        if device != self.device() {
            return Err(Error::DeviceMismatch {
                left: self.device(),
                right: other.device(),
            });
        }
        if broadcast_shape(self.shape(), other.shape())? != self.shape() {
            return Err(Error::InvalidArgument(
                "in-place broadcasting cannot change the destination shape",
            ));
        }
        let source_tracked = self.dtype().is_differentiable() && other.requires_grad();
        with_tensor!(
            self,
            |input| {
                input.check_grad_for_write(source_tracked)?;
                input.check_write_layout()?;
                self.check_overlap(other, true)
            },
            meta | input | input.check_grad_for_write(source_tracked)
        )
    }

    pub(super) fn store_pointwise(&self, result: &Self) -> Result<()> {
        if let Self::Meta(input) = self {
            input.fill_()
        } else {
            self.copy_cpu_(&result.to_dtype(self.dtype())?)
        }
    }
}

fn all_mask_values(tensor: TypedTensor) -> Result<bool> {
    match tensor {
        TypedTensor::Bool(mask) => Ok(mask.data().iter().all(|&value| value)),
        TypedTensor::Meta(_) => Err(Error::NoData),
        _ => unreachable!("predicate always emits boolean"),
    }
}
