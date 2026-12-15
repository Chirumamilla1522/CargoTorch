use crate::{DType, Error, Result};

use crate::tensor::{transcendental::Transcendental, unary::UnarySaved, MetaTensor};

use super::TypedTensor;

macro_rules! transcendental_methods {
    ($($name:ident, $inplace:ident => $op:ident),+ $(,)?) => {
        $(
            pub fn $name(&self) -> Result<Self> {
                self.transcendental(Transcendental::$op)
            }

            pub fn $inplace(&self) -> Result<()> {
                self.arithmetic_inplace(self, || self.$name())
            }
        )+
    };
}

impl TypedTensor {
    transcendental_methods!(
        exp, exp_ => Exp,
        exp2, exp2_ => Exp2,
        expm1, expm1_ => Expm1,
        log, log_ => Log,
        log2, log2_ => Log2,
        log10, log10_ => Log10,
        log1p, log1p_ => Log1p,
        sin, sin_ => Sin,
        cos, cos_ => Cos,
        tan, tan_ => Tan,
        sinh, sinh_ => Sinh,
        cosh, cosh_ => Cosh,
        tanh, tanh_ => Tanh,
        sigmoid, sigmoid_ => Sigmoid,
        sinc, sinc_ => Sinc,
        deg2rad, deg2rad_ => Deg2rad,
        rad2deg, rad2deg_ => Rad2deg,
    );

    fn transcendental(&self, op: Transcendental) -> Result<Self> {
        let dtype = self.dtype();
        if dtype.is_complex() && op.real_only() {
            return Err(Error::InvalidArgument(
                "angle conversion requires a real tensor",
            ));
        }
        let dtype = if dtype.is_differentiable() {
            dtype
        } else {
            DType::F32
        };
        let input = self.to_dtype(dtype)?;
        let layout = input.pointwise_layout(&input, dtype)?;
        let result = match &input {
            Self::Meta(_) => {
                let saved = op.saved();
                let versions = if matches!(saved, UnarySaved::Input) {
                    vec![self.saved_version()]
                } else {
                    Vec::new()
                };
                let output = MetaTensor::operation(layout, dtype, [self], versions);
                if matches!(saved, UnarySaved::Output) {
                    output.saving_output().into()
                } else {
                    output.into()
                }
            }
            Self::F16(input) => input.transcendental(layout, op).into(),
            Self::BF16(input) => input.transcendental(layout, op).into(),
            Self::F32(input) => input.transcendental(layout, op).into(),
            Self::F64(input) => input.transcendental(layout, op).into(),
            Self::C64(input) => input.transcendental(layout, op).into(),
            Self::C128(input) => input.transcendental(layout, op).into(),
            _ => {
                return Err(Error::InvalidArgument(
                    "CPU transcendental operation does not support the input dtype",
                ))
            }
        };
        Ok(result)
    }
}
