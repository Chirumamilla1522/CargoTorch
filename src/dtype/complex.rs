use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, Neg, Sub, SubAssign};

use super::{
    sealed, DType, Float16, FloatElement, FloatMath, NumericMath, ScalarValue, TensorElement,
};

/// A complex value stored as adjacent real and imaginary components.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

/// Complex32 with two IEEE binary16 components.
pub type ComplexFloat16 = Complex<Float16>;
/// Complex64 with two F32 components.
pub type Complex32 = Complex<f32>;
/// Complex128 with two F64 components.
pub type Complex64 = Complex<f64>;

impl<T> Complex<T> {
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: FloatElement> Complex<T> {
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    pub fn abs(self) -> T {
        T::from_opmath(self.re.to_opmath().hypot(self.im.to_opmath()))
    }

    pub fn exp(self) -> Self {
        let magnitude = self.re.to_opmath().exp();
        let (sin, cos) = self.im.to_opmath().sin_cos();
        let im = if self.im == T::ZERO {
            self.im
        } else {
            T::from_opmath(magnitude * sin)
        };
        Self::new(T::from_opmath(magnitude * cos), im)
    }

    pub fn ln(self) -> Self {
        let re = self.re.to_opmath();
        let im = self.im.to_opmath();
        Self::new(
            T::from_opmath(re.hypot(im).ln()),
            T::from_opmath(im.atan2(re)),
        )
    }
}

impl<T: FloatElement> Add for Complex<T> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl<T: FloatElement> Sub for Complex<T> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl<T: FloatElement> Neg for Complex<T> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl<T: FloatElement> Mul for Complex<T> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let (a, b) = (self.re.to_opmath(), self.im.to_opmath());
        let (c, d) = (rhs.re.to_opmath(), rhs.im.to_opmath());
        Self::new(T::from_opmath(a * c - b * d), T::from_opmath(a * d + b * c))
    }
}

impl<T: FloatElement> Div for Complex<T> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let (a, b) = (self.re.to_opmath(), self.im.to_opmath());
        let (c, d) = (rhs.re.to_opmath(), rhs.im.to_opmath());
        let zero = T::OpMath::ZERO;
        let one = T::OpMath::ONE;
        let abs_c = if c < zero { -c } else { c };
        let abs_d = if d < zero { -d } else { d };
        let (re, im) = if c == zero && d == zero {
            // ATen's Apple build preserves the sign of each zero divisor.
            #[cfg(target_vendor = "apple")]
            let zero_divisors = (abs_c, abs_d);
            #[cfg(not(target_vendor = "apple"))]
            let zero_divisors = (zero, zero);
            (a / zero_divisors.0, b / zero_divisors.1)
        } else if abs_c >= abs_d {
            let ratio = d / c;
            let scale = one / (c + d * ratio);
            ((a + b * ratio) * scale, (b - a * ratio) * scale)
        } else {
            let ratio = c / d;
            let scale = one / (d + c * ratio);
            ((a * ratio + b) * scale, (b * ratio - a) * scale)
        };
        Self::new(T::from_opmath(re), T::from_opmath(im))
    }
}

macro_rules! assign {
    ($trait:ident, $method:ident, $operator:tt) => {
        impl<T: FloatElement> $trait for Complex<T> {
            fn $method(&mut self, rhs: Self) {
                *self = *self $operator rhs;
            }
        }
    };
}

assign!(AddAssign, add_assign, +);
assign!(SubAssign, sub_assign, -);
assign!(DivAssign, div_assign, /);

impl<T: FloatElement> Sum<Self> for Complex<T> {
    fn sum<I: Iterator<Item = Self>>(values: I) -> Self {
        let mut re = T::OpMath::ZERO;
        let mut im = T::OpMath::ZERO;
        for value in values {
            re += value.re.to_opmath();
            im += value.im.to_opmath();
        }
        Self::new(T::from_opmath(re), T::from_opmath(im))
    }
}

macro_rules! complex_element {
    ($type:ty, $math:ty, $dtype:ident) => {
        impl sealed::Sealed for Complex<$type> {}

        impl TensorElement for Complex<$type> {
            type OpMath = Complex<$math>;
            const DTYPE: DType = DType::$dtype;
            const ZERO: Self = Self::new(<$type>::ZERO, <$type>::ZERO);
            const ONE: Self = Self::new(<$type>::ONE, <$type>::ZERO);

            fn to_opmath(self) -> Self::OpMath {
                Complex::new(self.re.to_opmath(), self.im.to_opmath())
            }

            fn from_opmath(value: Self::OpMath) -> Self {
                Self::new(
                    <$type>::from_opmath(value.re),
                    <$type>::from_opmath(value.im),
                )
            }

            fn to_scalar(self) -> ScalarValue {
                ScalarValue::Complex {
                    re: self.re.into(),
                    im: self.im.into(),
                }
            }

            fn from_scalar(value: ScalarValue) -> Self {
                match value {
                    ScalarValue::Complex { re, im } => Self::new(
                        <$type>::from_scalar(ScalarValue::Float(re)),
                        <$type>::from_scalar(ScalarValue::Float(im)),
                    ),
                    real => Self::new(<$type>::from_scalar(real), <$type>::ZERO),
                }
            }

            fn conjugate(self) -> Self {
                self.conj()
            }

            fn negate(self) -> Self {
                -self
            }

            fn accumulate(self, value: Self) -> Self {
                self + value
            }

            fn divide_count(self, count: usize) -> Self {
                Self::new(self.re.divide_count(count), self.im.divide_count(count))
            }
        }

        impl NumericMath for Complex<$type> {
            fn from_f64(value: f64) -> Self {
                Self::new(<$type>::from_f64(value), <$type>::ZERO)
            }
        }
    };
}

complex_element!(Float16, f32, C32);
complex_element!(f32, f32, C64);
complex_element!(f64, f64, C128);
