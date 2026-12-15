use std::cmp::Ordering;
use std::fmt;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, Neg, Sub, SubAssign};

use super::{sealed, DType, FloatMath, NumericMath, ScalarValue, TensorElement};

/// IEEE binary16 storage with round-to-nearest, ties-to-even conversion.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct Float16(u16);

impl Float16 {
    pub fn from_f32(value: f32) -> Self {
        Self::from_f64(f64::from(value))
    }

    pub fn from_f64(value: f64) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 48) as u16) & 0x8000;
        let exponent = ((bits >> 52) & 0x7ff) as u32;
        let fraction = bits & ((1 << 52) - 1);
        // Binary16 spans exponents -14 through 15, with subnormals in units of 2^-24.
        let magnitude = match exponent {
            2047 if fraction != 0 => 0x7e00,
            1039.. => 0x7c00,
            0..=997 => 0,
            998..=1008 => round_to_even((1 << 52) | fraction, 1051 - exponent) as u16,
            _ => (((exponent - 1008) as u16) << 10) + round_to_even(fraction, 42) as u16,
        };
        Self(sign | magnitude)
    }

    pub fn to_f32(self) -> f32 {
        let sign = u32::from(self.0 & 0x8000) << 16;
        let exponent = u32::from((self.0 >> 10) & 0x1f);
        let fraction = u32::from(self.0 & 0x03ff);
        let magnitude = match exponent {
            0 => (fraction as f32 * f32::from_bits(103 << 23)).to_bits(),
            31 => 0x7f80_0000 | (fraction << 13),
            _ => ((exponent + 112) << 23) | (fraction << 13),
        };
        f32::from_bits(sign | magnitude)
    }

    fn from_cpu_f64(value: f64) -> Self {
        // ATen CPU uses a native half conversion on AArch64. Its software
        // half constructor on other architectures takes an F32 argument.
        if cfg!(target_arch = "aarch64") {
            Self::from_f64(value)
        } else {
            Self::from_f32(value as f32)
        }
    }
}

fn round_to_even(bits: u64, shift: u32) -> u64 {
    let whole = bits >> shift;
    let fraction = bits & ((1 << shift) - 1);
    let tie = 1 << (shift - 1);
    whole + u64::from(fraction > tie || (fraction == tie && whole & 1 != 0))
}

/// Bfloat16 storage with round-to-nearest, ties-to-even conversion from F32.
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct BFloat16(u16);

impl BFloat16 {
    pub fn from_f32(value: f32) -> Self {
        if value.is_nan() {
            return Self(0x7fc0);
        }
        let bits = value.to_bits();
        let bias = 0x7fff + ((bits >> 16) & 1);
        Self(((bits + bias) >> 16) as u16)
    }

    pub fn from_f64(value: f64) -> Self {
        Self::from_f32(value as f32)
    }

    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }

    fn from_cpu_f64(value: f64) -> Self {
        Self::from_f64(value)
    }
}

macro_rules! real_arithmetic {
    ($type:ty, $trait:ident, $method:ident, $operator:tt) => {
        impl $trait for $type {
            type Output = Self;

            fn $method(self, rhs: Self) -> Self {
                Self::from_f32(self.to_f32() $operator rhs.to_f32())
            }
        }
    };
}

macro_rules! reduced_float {
    ($type:ident, $dtype:ident, $one:expr, $negative_infinity:expr) => {
        impl $type {
            pub const fn from_bits(bits: u16) -> Self {
                Self(bits)
            }

            pub const fn to_bits(self) -> u16 {
                self.0
            }

            pub const fn to_le_bytes(self) -> [u8; 2] {
                self.0.to_le_bytes()
            }

            pub const fn from_le_bytes(bytes: [u8; 2]) -> Self {
                Self(u16::from_le_bytes(bytes))
            }
        }

        impl sealed::Sealed for $type {}

        impl fmt::Debug for $type {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.to_f32().fmt(formatter)
            }
        }

        impl PartialEq for $type {
            fn eq(&self, other: &Self) -> bool {
                self.to_f32() == other.to_f32()
            }
        }

        impl PartialOrd for $type {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                self.to_f32().partial_cmp(&other.to_f32())
            }
        }

        impl From<$type> for f32 {
            fn from(value: $type) -> Self {
                value.to_f32()
            }
        }

        impl From<$type> for f64 {
            fn from(value: $type) -> Self {
                f64::from(value.to_f32())
            }
        }

        real_arithmetic!($type, Add, add, +);
        real_arithmetic!($type, Sub, sub, -);
        real_arithmetic!($type, Mul, mul, *);
        real_arithmetic!($type, Div, div, /);

        impl Neg for $type {
            type Output = Self;

            fn neg(self) -> Self {
                Self(self.0 ^ 0x8000)
            }
        }

        impl AddAssign for $type {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl SubAssign for $type {
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }

        impl DivAssign for $type {
            fn div_assign(&mut self, rhs: Self) {
                *self = *self / rhs;
            }
        }

        impl Sum<Self> for $type {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                Self::from_f32(iter.map(Self::to_f32).sum())
            }
        }

        impl TensorElement for $type {
            type OpMath = f32;

            fn to_opmath(self) -> f32 {
                self.to_f32()
            }

            fn from_opmath(value: f32) -> Self {
                Self::from_f32(value)
            }

            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = Self(0);
            const ONE: Self = Self($one);

            fn to_scalar(self) -> ScalarValue {
                ScalarValue::Float(f64::from(self))
            }

            fn from_scalar(value: ScalarValue) -> Self {
                match value {
                    ScalarValue::Bool(value) => Self::from_f32(f32::from(u8::from(value))),
                    ScalarValue::Integer(value) => Self::from_f64(value as f64),
                    ScalarValue::Float(value) => Self::from_cpu_f64(value),
                    ScalarValue::Complex { re, .. } => Self::from_cpu_f64(re),
                }
            }

            fn accumulate(self, value: Self) -> Self {
                self + value
            }

            fn negate(self) -> Self {
                -self
            }

            fn divide_count(self, count: usize) -> Self {
                Self::from_f32(self.to_f32() / count as f32)
            }
        }

        impl NumericMath for $type {
            fn from_f64(value: f64) -> Self {
                Self::from_f64(value)
            }
        }

        impl FloatMath for $type {
            const NEG_INFINITY: Self = Self($negative_infinity);

            fn exp(self) -> Self {
                Self::from_f32(self.to_f32().exp())
            }

            fn ln(self) -> Self {
                Self::from_f32(self.to_f32().ln())
            }

            fn tanh(self) -> Self {
                Self::from_f32(self.to_f32().tanh())
            }

            fn powi(self, exponent: i32) -> Self {
                Self::from_f32(self.to_f32().powi(exponent))
            }

            fn max(self, other: Self) -> Self {
                if other > self || self.is_nan() { other } else { self }
            }

            fn is_nan(self) -> bool {
                self.to_f32().is_nan()
            }

            fn hypot(self, other: Self) -> Self {
                Self::from_f32(self.to_f32().hypot(other.to_f32()))
            }

            fn sin_cos(self) -> (Self, Self) {
                let (sin, cos) = self.to_f32().sin_cos();
                (Self::from_f32(sin), Self::from_f32(cos))
            }

            fn atan2(self, other: Self) -> Self {
                Self::from_f32(self.to_f32().atan2(other.to_f32()))
            }
        }
    };
}

reduced_float!(Float16, F16, 0x3c00, 0xfc00);
reduced_float!(BFloat16, BF16, 0x3f80, 0xff80);
