use crate::{is_grad_enabled, no_grad, DType, Device, Error, Result, ScalarValue};

use crate::tensor::{
    layout::Layout,
    power::{Power, Root},
    MetaTensor, SavedVersion,
};

use super::{selection::validate_scalar, TypedTensor};

const SQUARE: ScalarValue = ScalarValue::Integer(2);

impl TypedTensor {
    /// Raises the base to each broadcasted tensor exponent.
    pub fn pow(&self, exponent: &Self) -> Result<Self> {
        self.power(
            exponent,
            self.result_type(exponent),
            Power::Tensors {
                boolean_exponent: exponent.dtype() == DType::Bool,
            },
        )
    }

    /// Raises each element to a wrapped scalar exponent.
    pub fn pow_scalar(&self, exponent: ScalarValue) -> Result<Self> {
        let dtype = self.result_type_scalar(exponent);
        let right = Self::full(&[], exponent, dtype, self.device(), false)?;
        self.power(&right, dtype, Power::Exponent(exponent))
    }

    /// Raises a wrapped scalar base to the exponents in this tensor.
    pub fn pow_from(&self, base: ScalarValue) -> Result<Self> {
        let dtype = self.result_type_scalar(base);
        let left = Self::full(&[], base, dtype, self.device(), false)?;
        left.power(self, dtype, Power::Base(base))
    }

    pub fn pow_(&self, exponent: &Self) -> Result<()> {
        self.arithmetic_inplace(exponent, || self.pow(exponent))
    }

    pub fn pow_scalar_(&self, exponent: ScalarValue) -> Result<()> {
        self.arithmetic_inplace(self, || self.pow_scalar(exponent))
    }

    /// Broadcasted power in F64 or C128, selected from the input dtypes.
    pub fn float_power(&self, exponent: &Self) -> Result<Self> {
        let dtype = float_power_dtype(self.dtype(), exponent.dtype());
        self.to_dtype(dtype)?.pow(&exponent.to_dtype(dtype)?)
    }

    pub fn float_power_scalar(&self, exponent: ScalarValue) -> Result<Self> {
        let dtype = float_power_dtype(self.dtype(), exponent.wrapped_dtype());
        self.to_dtype(dtype)?
            .pow_scalar(power_scalar_cast(exponent, dtype))
    }

    pub fn float_power_from(&self, base: ScalarValue) -> Result<Self> {
        let dtype = float_power_dtype(self.dtype(), base.wrapped_dtype());
        self.to_dtype(dtype)?
            .pow_from(power_scalar_cast(base, dtype))
    }

    pub fn float_power_(&self, exponent: &Self) -> Result<()> {
        let dtype = self.check_float_power_destination(exponent.dtype())?;
        self.pow_(&exponent.to_dtype(dtype)?)
    }

    pub fn float_power_scalar_(&self, exponent: ScalarValue) -> Result<()> {
        let dtype = self.check_float_power_destination(exponent.wrapped_dtype())?;
        self.pow_scalar_(power_scalar_cast(exponent, dtype))
    }

    fn check_float_power_destination(&self, other: DType) -> Result<DType> {
        let dtype = float_power_dtype(self.dtype(), other);
        if self.dtype() != dtype {
            return Err(Error::InvalidArgument(
                "in-place float_power requires an F64 or C128 destination matching the result dtype",
            ));
        }
        Ok(dtype)
    }

    pub fn square(&self) -> Result<Self> {
        self.pow_scalar(SQUARE)
    }

    pub fn square_(&self) -> Result<()> {
        self.pow_scalar_(SQUARE)
    }

    pub fn sqrt(&self) -> Result<Self> {
        self.root(Root::Sqrt)
    }

    pub fn sqrt_(&self) -> Result<()> {
        self.arithmetic_inplace(self, || self.sqrt())
    }

    pub fn rsqrt(&self) -> Result<Self> {
        self.root(Root::Rsqrt)
    }

    pub fn rsqrt_(&self) -> Result<()> {
        self.arithmetic_inplace(self, || self.rsqrt())
    }

    pub fn reciprocal(&self) -> Result<Self> {
        self.root(Root::Reciprocal)
    }

    pub fn reciprocal_(&self) -> Result<()> {
        self.arithmetic_inplace(self, || self.reciprocal())
    }

    fn root(&self, op: Root) -> Result<Self> {
        let dtype = self.dtype();
        let dtype = if dtype.is_differentiable() {
            dtype
        } else {
            DType::F32
        };
        let input = self.to_dtype(dtype)?;
        let layout = input.pointwise_layout(&input, dtype)?;
        let result = match &input {
            Self::Meta(_) => MetaTensor::operation(layout, dtype, [self], Vec::new())
                .saving_output()
                .into(),
            Self::F16(input) => input.root(layout, op).into(),
            Self::BF16(input) => input.root(layout, op).into(),
            Self::F32(input) => input.root(layout, op).into(),
            Self::F64(input) => input.root(layout, op).into(),
            Self::C64(input) => input.root(layout, op).into(),
            Self::C128(input) => input.root(layout, op).into(),
            _ => {
                return Err(Error::InvalidArgument(
                    "CPU root operation requires a supported numeric dtype",
                ))
            }
        };
        Ok(result)
    }

    fn power(&self, exponent: &Self, mut dtype: DType, power: Power) -> Result<Self> {
        let device = self.common_device(exponent, true)?;
        if device == Device::Meta && dtype == DType::Bool {
            dtype = DType::I64;
        }
        if device == Device::Cpu {
            if let Power::Exponent(scalar) = power {
                if !self.dtype().is_differentiable()
                    && matches!(scalar, ScalarValue::Integer(exp) if exp < 0)
                {
                    return Err(Error::InvalidArgument(
                        "integers cannot be raised to a negative scalar integer power",
                    ));
                }
                if power.constant().is_none() && !matches!(dtype, DType::F32 | DType::F64) {
                    validate_scalar(scalar, dtype)?;
                }
            }
            if matches!(dtype, DType::Bool | DType::C32) && power.constant().is_none() {
                return Err(Error::InvalidArgument(
                    "CPU power does not support the promoted dtype",
                ));
            }
        }
        let saved = [self.saved_version(), exponent.saved_version()];
        let (left, right) = (self.to_dtype(dtype)?, exponent.to_dtype(dtype)?);
        let mut layout = left.pointwise_layout(&right, dtype)?;
        if device == Device::Meta {
            let result =
                MetaTensor::operation(layout, dtype, [self, exponent], power.saved(&saved));
            return Ok(if exponent.requires_grad() {
                let result = result.saving_output();
                if let Some(error) = power.exponent_backward_error(dtype) {
                    result.with_backward_error(error)
                } else {
                    result
                }
            } else {
                result
            }
            .into());
        }
        if matches!(power, Power::Base(_)) {
            layout = Layout::dense(layout.shape, layout.len);
        }
        let decremented = if matches!(
            power,
            Power::Tensors {
                boolean_exponent: false
            }
        ) && self.requires_grad()
            && is_grad_enabled()
            && exponent.dtype() != dtype
        {
            // Subtraction in PyTorch occurs in the original exponent dtype.
            Some(no_grad(|| {
                exponent
                    .sub(&exponent.wrapped_pointwise_scalar(ScalarValue::Integer(1))?)?
                    .to_dtype(dtype)
            })?)
        } else {
            None
        };
        Self::cpu_power(left, right, layout, power, decremented, saved)
    }

    fn cpu_power(
        left: Self,
        right: Self,
        layout: Layout,
        power: Power,
        decremented: Option<Self>,
        saved: [SavedVersion; 2],
    ) -> Result<Self> {
        macro_rules! floats {
            ($($variant:ident),+) => {
                match (left, right) {
                    $((Self::$variant(left), Self::$variant(right)) => {
                        let decremented = match &decremented {
                            Some(Self::$variant(value)) => Some(value),
                            _ => None,
                        };
                        left.floating_power(&right, layout, power, decremented, saved)?.into()
                    },)+
                    (Self::Bool(left), Self::Bool(right)) => left.integer_power(&right, layout, power)?.into(),
                    (Self::U8(left), Self::U8(right)) => left.integer_power(&right, layout, power)?.into(),
                    (Self::I8(left), Self::I8(right)) => left.integer_power(&right, layout, power)?.into(),
                    (Self::I16(left), Self::I16(right)) => left.integer_power(&right, layout, power)?.into(),
                    (Self::I32(left), Self::I32(right)) => left.integer_power(&right, layout, power)?.into(),
                    (Self::I64(left), Self::I64(right)) => left.integer_power(&right, layout, power)?.into(),
                    _ => unreachable!("validated CPU power dtype"),
                }
            };
        }
        Ok(floats!(F16, BF16, F32, F64, C32, C64, C128))
    }
}

fn float_power_dtype(left: DType, right: DType) -> DType {
    if left.is_complex() || right.is_complex() {
        DType::C128
    } else {
        DType::F64
    }
}

fn power_scalar_cast(value: ScalarValue, dtype: DType) -> ScalarValue {
    let (re, im) = value.parts_f64();
    if dtype.is_complex() {
        ScalarValue::Complex { re, im }
    } else {
        ScalarValue::Float(re)
    }
}
