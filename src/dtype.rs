use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, Neg, Sub, SubAssign};

mod complex;
mod half;
pub use complex::{Complex, Complex32, Complex64, ComplexFloat16};
pub use half::{BFloat16, Float16};

/// Scalar types with dense CPU storage in RuTorch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    Bool,
    U8,
    I8,
    I16,
    I32,
    I64,
    F16,
    BF16,
    F32,
    F64,
    C32,
    C64,
    C128,
}

impl DType {
    pub(crate) fn scalar_type_name(self) -> &'static str {
        match self {
            Self::Bool => "Bool",
            Self::U8 => "Byte",
            Self::I8 => "Char",
            Self::I16 => "Short",
            Self::I32 => "Int",
            Self::I64 => "Long",
            Self::F16 => "Half",
            Self::BF16 => "BFloat16",
            Self::F32 => "Float",
            Self::F64 => "Double",
            Self::C32 => "ComplexHalf",
            Self::C64 => "ComplexFloat",
            Self::C128 => "ComplexDouble",
        }
    }

    pub fn is_floating_point(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }

    pub fn is_complex(self) -> bool {
        matches!(self, Self::C32 | Self::C64 | Self::C128)
    }

    pub(crate) fn is_differentiable(self) -> bool {
        self.is_floating_point() || self.is_complex()
    }

    pub fn item_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::F32 | Self::C32 => 4,
            Self::I64 | Self::F64 | Self::C64 => 8,
            Self::C128 => 16,
        }
    }

    /// Promotes two supported scalar types without considering tensor rank.
    pub fn promote(self, other: Self) -> Self {
        if self.is_complex() || other.is_complex() {
            return self.to_complex().max(other.to_complex());
        }
        match (self, other) {
            (Self::U8, Self::I8) | (Self::I8, Self::U8) => Self::I16,
            (Self::F16, Self::BF16) | (Self::BF16, Self::F16) => Self::F32,
            _ => self.max(other),
        }
    }

    /// Checks PyTorch's scalar-category casting rule for an existing destination dtype.
    pub fn can_cast(self, to: Self) -> bool {
        (!self.is_complex() || to.is_complex())
            && (!self.is_floating_point() || to.is_differentiable())
            && (to != Self::Bool || self == Self::Bool)
    }

    /// Applies PyTorch's rank-zero versus dimensioned tensor promotion.
    pub fn result_type(self, rank: usize, other: Self, other_rank: usize) -> Self {
        (match (rank == 0, other_rank == 0) {
            (true, false) => Some((other, self)),
            (false, true) => Some((self, other)),
            _ => None,
        })
        .map_or_else(
            || self.promote(other),
            |(higher, lower)| {
                if higher.is_complex() {
                    higher
                } else if lower.is_complex() {
                    if higher.is_floating_point() {
                        higher.to_complex()
                    } else {
                        lower
                    }
                } else if higher.is_floating_point() {
                    higher
                } else if lower.is_floating_point() || higher == Self::Bool {
                    higher.promote(lower)
                } else {
                    higher
                }
            },
        )
    }

    fn to_complex(self) -> Self {
        match self {
            Self::F64 | Self::C128 => Self::C128,
            Self::F32 | Self::BF16 | Self::C64 => Self::C64,
            _ => Self::C32,
        }
    }
}

/// A scalar value with lossless representation of the supported integer types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScalarValue {
    Bool(bool),
    Integer(i64),
    Float(f64),
    Complex { re: f64, im: f64 },
}

impl ScalarValue {
    pub(crate) fn wrapped_dtype(self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Integer(_) => DType::I64,
            Self::Float(_) => DType::F32,
            Self::Complex { .. } => DType::C64,
        }
    }

    pub(crate) fn integer(self) -> i64 {
        match self {
            Self::Bool(value) => i64::from(value),
            Self::Integer(value) => value,
            Self::Float(value) => value as i64,
            Self::Complex { re, .. } => re as i64,
        }
    }

    pub(crate) fn parts_f64(self) -> (f64, f64) {
        match self {
            Self::Bool(value) => (f64::from(u8::from(value)), 0.0),
            Self::Integer(value) => (value as f64, 0.0),
            Self::Float(value) => (value, 0.0),
            Self::Complex { re, im } => (re, im),
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A type supported by the dense CPU tensor storage.
pub trait TensorElement: sealed::Sealed + Copy + Debug + Default + PartialEq + 'static {
    /// The scalar type used by kernels that accumulate or use intermediate arithmetic.
    type OpMath: TensorElement;
    fn to_opmath(self) -> Self::OpMath;
    fn from_opmath(value: Self::OpMath) -> Self;

    const DTYPE: DType;
    const ZERO: Self;
    const ONE: Self;

    fn to_scalar(self) -> ScalarValue;
    fn from_scalar(value: ScalarValue) -> Self;
    /// Conjugates a complex element and leaves a real element unchanged.
    fn conjugate(self) -> Self {
        self
    }

    #[doc(hidden)]
    fn negate(self) -> Self {
        self
    }
    #[doc(hidden)]
    fn accumulate(self, value: Self) -> Self;
    #[doc(hidden)]
    fn divide_count(self, count: usize) -> Self;
}

impl sealed::Sealed for bool {}

impl TensorElement for bool {
    type OpMath = Self;
    fn to_opmath(self) -> Self {
        self
    }
    fn from_opmath(value: Self) -> Self {
        value
    }

    const DTYPE: DType = DType::Bool;
    const ZERO: Self = false;
    const ONE: Self = true;

    fn to_scalar(self) -> ScalarValue {
        ScalarValue::Bool(self)
    }

    fn from_scalar(value: ScalarValue) -> Self {
        match value {
            ScalarValue::Bool(value) => value,
            ScalarValue::Integer(value) => value != 0,
            ScalarValue::Float(value) => value != 0.0,
            ScalarValue::Complex { re, im } => re != 0.0 || im != 0.0,
        }
    }

    fn accumulate(self, value: Self) -> Self {
        self || value
    }

    fn divide_count(self, _count: usize) -> Self {
        self
    }
}

macro_rules! integer_elements {
    ($($type:ty => $dtype:ident),+ $(,)?) => {$(
        impl sealed::Sealed for $type {}
        impl TensorElement for $type {
            type OpMath = Self;
            fn to_opmath(self) -> Self { self }
            fn from_opmath(value: Self) -> Self { value }

            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = 0;
            const ONE: Self = 1;

            fn to_scalar(self) -> ScalarValue {
                ScalarValue::Integer(i64::from(self))
            }

            fn from_scalar(value: ScalarValue) -> Self {
                value.integer() as Self
            }

            fn accumulate(self, value: Self) -> Self {
                self.wrapping_add(value)
            }

            fn divide_count(self, count: usize) -> Self {
                (i128::from(self) / count as i128) as Self
            }
        }
    )+};
}

integer_elements!(u8 => U8, i8 => I8, i16 => I16, i32 => I32, i64 => I64);

/// Arithmetic shared by real floating-point and complex elements.
pub trait NumericMath:
    TensorElement
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + DivAssign
    + Sum<Self>
{
    fn from_f64(value: f64) -> Self;
}

/// A numeric element with an arithmetic accumulator used by CPU kernels.
pub trait NumericElement: NumericMath + TensorElement<OpMath: NumericMath> {}
impl<T: NumericMath + TensorElement<OpMath: NumericMath>> NumericElement for T {}

/// Arithmetic on a real floating-point element.
pub trait FloatMath: NumericMath + Into<f64> + PartialOrd {
    const NEG_INFINITY: Self;

    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn tanh(self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn max(self, other: Self) -> Self;
    fn is_nan(self) -> bool;
    fn hypot(self, other: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn atan2(self, other: Self) -> Self;
}

/// A floating-point element and its floating-point kernel accumulator.
pub trait FloatElement: FloatMath + TensorElement<OpMath: FloatMath> {}

impl<T: FloatMath + TensorElement<OpMath: FloatMath>> FloatElement for T {}

macro_rules! float_elements {
    ($($type:ty => $dtype:ident),+ $(,)?) => {$(
        impl sealed::Sealed for $type {}
        impl TensorElement for $type {
            type OpMath = Self;
            fn to_opmath(self) -> Self { self }
            fn from_opmath(value: Self) -> Self { value }

            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            fn to_scalar(self) -> ScalarValue {
                ScalarValue::Float(f64::from(self))
            }

            fn from_scalar(value: ScalarValue) -> Self {
                match value {
                    ScalarValue::Bool(value) => u8::from(value) as Self,
                    ScalarValue::Integer(value) => value as Self,
                    ScalarValue::Float(value) => value as Self,
                    ScalarValue::Complex { re, .. } => re as Self,
                }
            }

            fn accumulate(self, value: Self) -> Self {
                self + value
            }

            fn negate(self) -> Self {
                -self
            }

            fn divide_count(self, count: usize) -> Self {
                self / count as Self
            }
        }

        impl NumericMath for $type {
            fn from_f64(value: f64) -> Self { value as Self }
        }

        impl FloatMath for $type {
            const NEG_INFINITY: Self = Self::NEG_INFINITY;
            fn exp(self) -> Self { self.exp() }
            fn ln(self) -> Self { self.ln() }
            fn tanh(self) -> Self { self.tanh() }
            fn powi(self, exponent: i32) -> Self { self.powi(exponent) }
            fn max(self, other: Self) -> Self { self.max(other) }
            fn is_nan(self) -> bool { self.is_nan() }
            fn hypot(self, other: Self) -> Self { self.hypot(other) }
            fn sin_cos(self) -> (Self, Self) { self.sin_cos() }
            fn atan2(self, other: Self) -> Self { self.atan2(other) }
        }
    )+};
}

float_elements!(f32 => F32, f64 => F64);
