use std::ops::Rem;

use crate::{
    is_grad_enabled, DType, Error, FloatElement, FloatMath, NumericElement, NumericMath, Result,
    ScalarValue, TensorElement,
};

use super::{broadcast_index, broadcast_strides, layout::Layout, CpuTensor, Edge, SavedVersion};

pub(super) fn multiply_scalar<T: NumericElement>(input: T, scalar: ScalarValue) -> T {
    if matches!(T::DTYPE, DType::F16 | DType::BF16) {
        return T::from_opmath(input.to_opmath() * T::OpMath::from_f64(scalar.parts_f64().0));
    }
    input * T::from_scalar(scalar)
}

/// Rounding applied after division. True division promotes integral inputs to F32.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DivisionRounding {
    True,
    Trunc,
    Floor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Arithmetic {
    Rounded(DivisionRounding),
    FloorDivide,
    Remainder,
    RemainderFrom,
    Fmod,
    Minimum,
    Maximum,
    Fmin,
    Fmax,
    CopySign,
}

impl Arithmetic {
    pub fn is_extremum(self) -> bool {
        matches!(
            self,
            Self::Minimum | Self::Maximum | Self::Fmin | Self::Fmax
        )
    }

    pub fn saved(self, for_right: bool, versions: &[SavedVersion; 2]) -> Vec<SavedVersion> {
        if self.backward_error().is_some() {
            Vec::new()
        } else if self == Self::CopySign {
            if for_right {
                Vec::new()
            } else {
                vec![versions[0].clone()]
            }
        } else if self.is_extremum() || for_right {
            versions.to_vec()
        } else if matches!(self, Self::Rounded(_)) {
            vec![versions[1].clone()]
        } else {
            Vec::new()
        }
    }

    pub fn backward_error(self) -> Option<&'static str> {
        match self {
            Self::FloorDivide => Some("floor_divide does not have a backward implementation"),
            Self::RemainderFrom => {
                Some("scalar-first remainder does not have a backward implementation")
            }
            _ => None,
        }
    }

    fn minimum(self) -> bool {
        matches!(self, Self::Minimum | Self::Fmin)
    }

    fn uses_precise_divisor(self) -> bool {
        matches!(self, Self::Rounded(_) | Self::FloorDivide)
    }

    pub fn integer<T: TensorElement>(self, a: T, b: T) -> Result<T> {
        let a = a.to_scalar().integer();
        let b = b.to_scalar().integer();
        let value = if self.is_extremum() {
            if self.minimum() {
                a.min(b)
            } else {
                a.max(b)
            }
        } else {
            if b == 0 {
                return Err(Error::InvalidArgument("integer division by zero"));
            }
            let remainder = a.wrapping_rem(b);
            let opposite_sign = remainder != 0 && (remainder < 0) != (b < 0);
            match self {
                Self::Rounded(DivisionRounding::Trunc) => a.wrapping_div(b),
                Self::FloorDivide | Self::Rounded(DivisionRounding::Floor) => {
                    a.wrapping_div(b).wrapping_sub(i64::from(opposite_sign))
                }
                Self::Fmod => remainder,
                Self::Remainder | Self::RemainderFrom if opposite_sign => remainder.wrapping_add(b),
                Self::Remainder | Self::RemainderFrom => remainder,
                _ => unreachable!("integer arithmetic dispatch"),
            }
        };
        Ok(T::from_scalar(ScalarValue::Integer(value)))
    }

    fn float<M: ArithmeticFloat>(self, a: M, b: M) -> M {
        match self {
            Self::FloorDivide | Self::Rounded(DivisionRounding::Floor) => div_floor(a, b),
            Self::Rounded(DivisionRounding::Trunc) => (a / b).truncate(),
            Self::Fmod => a % b,
            Self::Remainder | Self::RemainderFrom => {
                let rem = a % b;
                if rem != M::ZERO && (rem < M::ZERO) != (b < M::ZERO) {
                    rem + b
                } else {
                    rem
                }
            }
            Self::Fmin if a.is_nan() => b,
            Self::Fmax if a.is_nan() => b,
            Self::Fmin | Self::Fmax if b.is_nan() => a,
            Self::Minimum | Self::Maximum if a.is_nan() || b.is_nan() => M::from_f64(f64::NAN),
            // The PyTorch Linux x86-64 wheel's scalar kernel keeps the first zero on a tie.
            Self::Fmin | Self::Fmax
                if cfg!(all(
                    target_os = "linux",
                    target_arch = "x86_64",
                    target_env = "gnu"
                )) && a == M::ZERO
                    && b == M::ZERO =>
            {
                a
            }
            Self::Fmin if a == M::ZERO && b == M::ZERO => {
                if a.negative_sign() || b.negative_sign() {
                    -M::ZERO
                } else {
                    M::ZERO
                }
            }
            Self::Fmax if a == M::ZERO && b == M::ZERO => {
                if a.negative_sign() && b.negative_sign() {
                    -M::ZERO
                } else {
                    M::ZERO
                }
            }
            Self::Minimum | Self::Fmin => {
                if a > b {
                    b
                } else {
                    a
                }
            }
            Self::Maximum | Self::Fmax => {
                if a < b {
                    b
                } else {
                    a
                }
            }
            Self::CopySign => a.with_sign_from(b),
            Self::Rounded(DivisionRounding::True) => {
                unreachable!("true division has its own dispatch")
            }
        }
    }

    fn gradients<T: FloatElement>(self, a: T::OpMath, b: T::OpMath) -> (Slope<T>, Slope<T>)
    where
        T::OpMath: ArithmeticFloat,
    {
        use Slope::{Half, Multiply, NegateMultiply, Pass, Zero};
        match self {
            Self::Rounded(_) | Self::FloorDivide | Self::RemainderFrom => (Zero, Zero),
            Self::Remainder => (Pass, NegateMultiply(T::from_opmath(div_floor(a, b)))),
            Self::Fmod => (Pass, NegateMultiply(T::from_opmath((a / b).truncate()))),
            Self::CopySign => {
                let ratio = if a == T::OpMath::ZERO {
                    T::OpMath::ZERO
                } else {
                    a.with_sign_from(b) / a
                };
                (Multiply(T::from_opmath(ratio)), Zero)
            }
            Self::Minimum | Self::Maximum => {
                if a == b {
                    (Half, Half)
                } else if (self.minimum() && a < b) || (!self.minimum() && a > b) {
                    (Pass, Zero)
                } else if (self.minimum() && a > b) || (!self.minimum() && a < b) {
                    (Zero, Pass)
                } else {
                    // When either argument is NaN, both ordered comparisons are false.
                    (Pass, Pass)
                }
            }
            Self::Fmin | Self::Fmax => {
                if b.is_nan() || (self.minimum() && a <= b) || (!self.minimum() && a >= b) {
                    (Pass, Zero)
                } else {
                    (Zero, Pass)
                }
            }
        }
    }
}

fn div_floor<M: ArithmeticFloat>(a: M, b: M) -> M {
    if b == M::ZERO {
        return a / b;
    }
    let remainder = a % b;
    let mut quotient = (a - remainder) / b;
    if remainder != M::ZERO && (b < M::ZERO) != (remainder < M::ZERO) {
        quotient -= M::ONE;
    }
    if quotient == M::ZERO {
        return M::ZERO.with_sign_from(a / b);
    }
    let floored = quotient.floor();
    if quotient - floored > M::from_f64(0.5) {
        floored + M::ONE
    } else {
        floored
    }
}

pub(super) trait ArithmeticFloat: FloatMath + Rem<Output = Self> {
    fn floor(self) -> Self;
    fn truncate(self) -> Self;
    fn with_sign_from(self, other: Self) -> Self;
    fn negative_sign(self) -> bool;
}

macro_rules! impl_arithmetic_float {
    ($($dtype:ty),+ $(,)?) => {$(
        impl ArithmeticFloat for $dtype {
            fn floor(self) -> Self { self.floor() }
            fn truncate(self) -> Self { self.trunc() }
            fn with_sign_from(self, other: Self) -> Self { self.copysign(other) }
            fn negative_sign(self) -> bool { self.is_sign_negative() }
        }
    )+}
}
impl_arithmetic_float!(f32, f64);

#[derive(Clone, Copy)]
enum Slope<T> {
    Pass,
    Zero,
    Half,
    Multiply(T),
    NegateMultiply(T),
}

impl<T: FloatElement> Slope<T> {
    fn apply(self, gradient: T) -> T {
        match self {
            Self::Pass => gradient,
            Self::Zero => T::ZERO,
            Self::Half => T::from_opmath(gradient.to_opmath() / T::OpMath::from_f64(2.)),
            Self::Multiply(factor) => T::from_opmath(gradient.to_opmath() * factor.to_opmath()),
            Self::NegateMultiply(factor) => {
                T::from_opmath(-gradient.to_opmath() * factor.to_opmath())
            }
        }
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_arithmetic(
        &self,
        other: &Self,
        layout: Layout,
        op: Arithmetic,
    ) -> Result<Self> {
        let mut values = vec![T::ZERO; layout.len];
        self.for_broadcast(other, &layout, |position, _, _, a, b| {
            values[layout.position(position)] = op.integer(a, b)?;
            Ok(())
        })?;
        Ok(Self::operation_with_layout(
            values.into(),
            layout,
            Vec::new(),
        ))
    }

    pub(super) fn negated_tensor(&self, layout: Layout) -> Self {
        let mut values = vec![T::ZERO; layout.len];
        for (index, &value) in self.data().iter().enumerate() {
            values[layout.position(index)] = if T::DTYPE.is_differentiable() {
                value.negate()
            } else {
                T::from_scalar(ScalarValue::Integer(
                    value.to_scalar().integer().wrapping_neg(),
                ))
            };
        }
        let edge = Edge::new(self, |gradient| {
            gradient.iter().map(|value| value.negate()).collect()
        });
        Self::operation_with_layout(values.into(), layout, vec![edge])
    }

    pub(super) fn for_broadcast(
        &self,
        other: &Self,
        layout: &Layout,
        mut apply: impl FnMut(usize, usize, usize, T, T) -> Result<()>,
    ) -> Result<()> {
        if layout.len != 0 {
            let left = self.data();
            let right = other.data();
            let left_strides = broadcast_strides(self.shape(), layout.shape.len());
            let right_strides = broadcast_strides(other.shape(), layout.shape.len());
            for position in 0..layout.len {
                let l = broadcast_index(position, &layout.shape, &left_strides);
                let r = broadcast_index(position, &layout.shape, &right_strides);
                apply(position, l, r, left[l], right[r])?;
            }
        }
        Ok(())
    }
}

impl<T: FloatElement> CpuTensor<T> {
    pub(super) fn float_arithmetic(
        &self,
        other: &Self,
        layout: Layout,
        op: Arithmetic,
        right_scalar: Option<f64>,
        saved: [SavedVersion; 2],
    ) -> Result<Self>
    where
        T::OpMath: ArithmeticFloat,
    {
        let unsupported = op.backward_error();
        let record = is_grad_enabled() && unsupported.is_none();
        let mut left = (record && self.requires_grad()).then(Vec::new);
        let mut right = (record && other.requires_grad()).then(Vec::new);
        let mut values = vec![T::ZERO; layout.len];
        let right_scalar = right_scalar.map(T::OpMath::from_f64);
        self.for_broadcast(other, &layout, |position, l, r, a, b| {
            let a = a.to_opmath();
            let b = b.to_opmath();
            let precise_b = right_scalar.unwrap_or(b);
            let forward_b = if op.uses_precise_divisor() {
                precise_b
            } else {
                b
            };
            values[layout.position(position)] = T::from_opmath(op.float(a, forward_b));
            if left.is_some() || right.is_some() {
                let backward_b = if matches!(op, Arithmetic::Remainder | Arithmetic::Fmod) {
                    precise_b
                } else {
                    b
                };
                let (left_slope, right_slope) = op.gradients(a, backward_b);
                if let Some(terms) = &mut left {
                    terms.push((l, left_slope));
                }
                if let Some(terms) = &mut right {
                    terms.push((r, right_slope));
                }
            }
            Ok(())
        })?;
        let mut edges = Vec::new();
        for (input, terms, for_right) in [(self, left, false), (other, right, true)] {
            if let Some(message) = unsupported {
                edges.push(Edge::unsupported(input, message));
            } else if let Some(terms) = terms {
                let size = input.numel();
                let mut edge = Edge::new(input, move |gradient| {
                    let mut values = vec![T::OpMath::ZERO; size];
                    for (&(position, slope), &value) in terms.iter().zip(gradient) {
                        values[position] += slope.apply(value).to_opmath();
                    }
                    values.into_iter().map(T::from_opmath).collect()
                });
                for version in op.saved(for_right, &saved) {
                    edge.save_version(version);
                }
                edges.push(edge);
            }
        }
        if op == Arithmetic::CopySign && record && self.requires_grad() {
            Ok(Self::operation_saving_output_layout(
                values.into(),
                layout,
                edges,
            ))
        } else {
            Ok(Self::operation_with_layout(values.into(), layout, edges))
        }
    }
}
