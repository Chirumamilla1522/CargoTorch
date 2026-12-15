use std::cmp::Ordering;

use crate::{Complex, DType, Float16, FloatElement, ScalarValue, TensorElement};

use super::{broadcast_index, broadcast_strides, layout::Layout, CpuTensor};

#[derive(Clone, Copy)]
pub(super) enum Predicate {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Xor,
    Close(Closeness),
}

#[derive(Clone, Copy)]
pub(super) struct Closeness {
    pub rtol: f64,
    pub atol: f64,
    pub equal_nan: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Check {
    LogicalNot,
    Nan,
    Infinite,
    Finite,
    PositiveInfinity,
    NegativeInfinity,
    SignBit,
    Real,
}

#[derive(Clone, Copy)]
pub(super) enum Bitwise {
    And,
    Or,
    Xor,
    LeftShift,
    RightShift,
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn single_nonzero_cpu(&self) -> bool {
        self.data()[0] != T::ZERO
    }

    pub(super) fn compare_cpu(
        &self,
        other: &Self,
        layout: Layout,
        op: Predicate,
    ) -> CpuTensor<bool> {
        self.map_binary_mask(other, layout, |a, b| op.eval(a, b))
    }

    pub(super) fn bitwise_cpu(&self, other: &Self, layout: Layout, op: Bitwise) -> Self {
        self.map_binary_mask(other, layout, |a, b| op.eval(a, b))
    }

    pub(super) fn check_cpu(&self, layout: Layout, check: Check) -> CpuTensor<bool> {
        self.map_unary_mask(layout, |value| check.eval(value))
    }

    pub(super) fn bitwise_not_cpu(&self, layout: Layout) -> Self {
        self.map_unary_mask(layout, |value| {
            if T::DTYPE == DType::Bool {
                T::from_scalar(ScalarValue::Bool(value == T::ZERO))
            } else {
                T::from_scalar(ScalarValue::Integer(!value.to_scalar().integer()))
            }
        })
    }

    fn map_binary_mask<U: TensorElement>(
        &self,
        other: &Self,
        layout: Layout,
        apply: impl Fn(T, T) -> U,
    ) -> CpuTensor<U> {
        if layout.len == 0 {
            return CpuTensor::operation_with_layout([].into(), layout, Vec::new());
        }
        let (left, right) = (self.data(), other.data());
        let left_strides = broadcast_strides(self.shape(), layout.shape.len());
        let right_strides = broadcast_strides(other.shape(), layout.shape.len());
        let mut values = vec![U::ZERO; layout.len];
        for index in 0..values.len() {
            let a = left[broadcast_index(index, &layout.shape, &left_strides)];
            let b = right[broadcast_index(index, &layout.shape, &right_strides)];
            values[layout.position(index)] = apply(a, b);
        }
        CpuTensor::operation_with_layout(values.into(), layout, Vec::new())
    }

    fn map_unary_mask<U: TensorElement>(
        &self,
        layout: Layout,
        apply: impl Fn(T) -> U,
    ) -> CpuTensor<U> {
        let input = self.data();
        let mut values = vec![U::ZERO; layout.len];
        for (index, &value) in input.iter().enumerate() {
            values[layout.position(index)] = apply(value);
        }
        CpuTensor::operation_with_layout(values.into(), layout, Vec::new())
    }
}

impl Predicate {
    pub fn is_ordered(self) -> bool {
        matches!(self, Self::Lt | Self::Le | Self::Gt | Self::Ge)
    }

    pub fn is_logical(self) -> bool {
        matches!(self, Self::And | Self::Or | Self::Xor)
    }

    fn eval<T: TensorElement>(self, a: T, b: T) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => compare_scalars(a, b) == Some(Ordering::Less),
            Self::Le => matches!(
                compare_scalars(a, b),
                Some(Ordering::Less | Ordering::Equal)
            ),
            Self::Gt => compare_scalars(a, b) == Some(Ordering::Greater),
            Self::Ge => matches!(
                compare_scalars(a, b),
                Some(Ordering::Greater | Ordering::Equal)
            ),
            Self::And => a != T::ZERO && b != T::ZERO,
            Self::Or => a != T::ZERO || b != T::ZERO,
            Self::Xor => (a != T::ZERO) != (b != T::ZERO),
            Self::Close(options) => options.eval(a, b),
        }
    }
}

fn compare_scalars<T: TensorElement>(a: T, b: T) -> Option<Ordering> {
    match (a.to_scalar(), b.to_scalar()) {
        (ScalarValue::Bool(a), ScalarValue::Bool(b)) => Some(a.cmp(&b)),
        (ScalarValue::Integer(a), ScalarValue::Integer(b)) => Some(a.cmp(&b)),
        (ScalarValue::Float(a), ScalarValue::Float(b)) => a.partial_cmp(&b),
        _ => unreachable!("ordered comparison operates on real or boolean values of one dtype"),
    }
}

impl Check {
    fn eval<T: TensorElement>(self, value: T) -> bool {
        if matches!(self, Self::LogicalNot) {
            return value == T::ZERO;
        }
        let (re, im) = match value.to_scalar() {
            ScalarValue::Complex { re, im } => (re, im),
            ScalarValue::Float(re) => (re, 0.),
            ScalarValue::Integer(re) => (re as f64, 0.),
            ScalarValue::Bool(re) => (f64::from(u8::from(re)), 0.),
        };
        match self {
            Self::LogicalNot => unreachable!(),
            Self::Nan => re.is_nan() || im.is_nan(),
            Self::Infinite => re.is_infinite() || im.is_infinite(),
            Self::Finite => re.is_finite() && im.is_finite(),
            Self::PositiveInfinity => re == f64::INFINITY,
            Self::NegativeInfinity => re == f64::NEG_INFINITY,
            Self::SignBit => re.is_sign_negative(),
            Self::Real => im == 0.,
        }
    }
}

impl Closeness {
    fn eval<T: TensorElement>(self, a: T, b: T) -> bool {
        if a == b || (self.equal_nan && Check::Nan.eval(a) && Check::Nan.eval(b)) {
            return true;
        }
        if self.rtol == 0. && self.atol == 0. {
            return false;
        }
        match (a.to_scalar(), b.to_scalar()) {
            (ScalarValue::Float(a), ScalarValue::Float(b)) => self.real::<T>(a, b),
            (a @ ScalarValue::Complex { .. }, b @ ScalarValue::Complex { .. }) => match T::DTYPE {
                DType::C32 => self.complex::<Float16>(a, b),
                DType::C64 => self.complex::<f32>(a, b),
                DType::C128 => self.complex::<f64>(a, b),
                _ => unreachable!(),
            },
            (a, b) => {
                self.real::<f32>(f64::from(a.integer() as f32), f64::from(b.integer() as f32))
            }
        }
    }

    fn real<T: TensorElement>(self, a: f64, b: f64) -> bool {
        let cast = |value| match T::from_scalar(ScalarValue::Float(value)).to_scalar() {
            ScalarValue::Float(value) => value,
            _ => unreachable!("closeness arithmetic uses a floating dtype"),
        };
        let (a, b) = (cast(a), cast(b));
        let allowed = cast(cast(self.atol) + cast(cast(self.rtol) * b).abs());
        let error = cast(a - b).abs();
        error.is_finite() && error <= allowed
    }

    fn complex<R: FloatElement>(self, a: ScalarValue, b: ScalarValue) -> bool {
        let convert = |v| match v {
            ScalarValue::Complex { re, im } => Complex::new(R::from_f64(re), R::from_f64(im)),
            _ => unreachable!(),
        };
        let (a, b) = (convert(a), convert(b));
        let allowed =
            R::from_f64(self.atol) + (Complex::new(R::from_f64(self.rtol), R::ZERO) * b).abs();
        let error = (a - b).abs();
        let error: f64 = error.into();
        error.is_finite() && error <= allowed.into()
    }
}

impl Bitwise {
    pub fn is_shift(self) -> bool {
        matches!(self, Self::LeftShift | Self::RightShift)
    }

    fn eval<T: TensorElement>(self, a: T, b: T) -> T {
        let a = a.to_scalar().integer();
        let b = b.to_scalar().integer();
        let bits = (T::DTYPE.item_size() * 8) as i64;
        let value = match self {
            Self::And => a & b,
            Self::Or => a | b,
            Self::Xor => a ^ b,
            Self::LeftShift if !(0..bits).contains(&b) => 0,
            Self::LeftShift => a.wrapping_shl(b as u32),
            Self::RightShift => {
                let maximum = bits - i64::from(T::DTYPE != DType::U8);
                let shift = if (0..maximum).contains(&b) {
                    b
                } else {
                    maximum
                };
                a >> shift
            }
        };
        T::from_scalar(ScalarValue::Integer(value))
    }
}
