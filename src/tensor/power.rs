use crate::{
    is_grad_enabled, Complex, DType, NumericElement, NumericMath, Result, ScalarValue,
    TensorElement,
};

use super::{
    arithmetic::multiply_scalar, layout::Layout, unary::UnarySaved, CpuTensor, Edge, SavedVersion,
    Storage,
};

#[derive(Clone, Copy)]
pub(super) enum Power {
    Tensors { boolean_exponent: bool },
    Exponent(ScalarValue),
    Base(ScalarValue),
}

impl Power {
    pub fn constant(self) -> Option<bool> {
        match self {
            Self::Exponent(exponent) if exponent.parts_f64() == (0.0, 0.0) => Some(true),
            Self::Exponent(exponent) if exponent.parts_f64() == (1.0, 0.0) => Some(false),
            Self::Base(ScalarValue::Bool(true)) => None,
            Self::Base(base) if base.parts_f64() == (1.0, 0.0) => Some(true),
            _ => None,
        }
    }

    pub fn saved(self, versions: &[SavedVersion; 2]) -> Vec<SavedVersion> {
        match self {
            Self::Tensors { .. } => versions.to_vec(),
            Self::Exponent(_) => vec![versions[0].clone()],
            Self::Base(_) => vec![versions[1].clone()],
        }
    }

    pub fn exponent_backward_error(self, dtype: DType) -> Option<&'static str> {
        if matches!(self, Self::Base(ScalarValue::Bool(_))) && !dtype.is_complex() {
            Some("power exponent backward requires a logarithm of the boolean scalar base")
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Root {
    Sqrt,
    Rsqrt,
    Reciprocal,
}

fn integer_power(mut base: i64, mut exponent: i64) -> i64 {
    if exponent < 0 {
        return match base {
            1 => 1,
            -1 if exponent & 1 == 0 => 1,
            -1 => -1,
            _ => 0,
        };
    }
    let mut result = 1i64;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        exponent >>= 1;
    }
    result
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_power(
        &self,
        exponent: &Self,
        layout: Layout,
        power: Power,
    ) -> Result<Self> {
        let mut values = vec![T::ZERO; layout.len];
        let constant = power.constant();
        self.for_broadcast(exponent, &layout, |position, _, _, base, exponent| {
            values[layout.position(position)] = match constant {
                Some(true) => T::ONE,
                Some(false) => base,
                None => T::from_scalar(ScalarValue::Integer(integer_power(
                    base.to_scalar().integer(),
                    exponent.to_scalar().integer(),
                ))),
            };
            Ok(())
        })?;
        Ok(Self::operation_with_layout(
            values.into(),
            layout,
            Vec::new(),
        ))
    }
}

pub(super) trait PowerMath: NumericMath {
    fn power(self, exponent: Self) -> Self;
    fn sqrt(self) -> Self;
    fn log(self) -> Self;
    fn precise_power(self, exponent: f64) -> Self;

    fn reciprocal(self) -> Self {
        Self::ONE / self
    }
}

macro_rules! real_power_math {
    ($type:ty) => {
        impl PowerMath for $type {
            fn power(self, exponent: Self) -> Self {
                self.powf(exponent)
            }

            fn sqrt(self) -> Self {
                self.sqrt()
            }

            fn log(self) -> Self {
                self.ln()
            }

            fn precise_power(self, exponent: f64) -> Self {
                f64::from(self).powf(exponent) as Self
            }
        }
    };
}

real_power_math!(f32);
real_power_math!(f64);

macro_rules! complex_power_math {
    ($type:ty) => {
        impl PowerMath for Complex<$type> {
            fn power(self, exponent: Self) -> Self {
                let value = exponent * self.ln();
                if value.re == <$type>::NEG_INFINITY && !value.im.is_finite() {
                    return Self::ZERO;
                }
                if value.re == <$type>::INFINITY && !value.im.is_finite() {
                    return Self::new(<$type>::INFINITY, <$type>::NAN);
                }
                value.exp()
            }

            fn sqrt(self) -> Self {
                let Self { re, im } = self;
                if im.is_infinite() {
                    return Self::new(<$type>::INFINITY, im);
                }
                if re.is_infinite() {
                    return if re.is_sign_positive() {
                        Self::new(
                            re,
                            if im.is_nan() {
                                im
                            } else {
                                (0.0 as $type).copysign(im)
                            },
                        )
                    } else {
                        Self::new(if im.is_nan() { im } else { 0.0 }, (-re).copysign(im))
                    };
                }
                if re.is_nan() || im.is_nan() {
                    return Self::new(<$type>::NAN, <$type>::NAN);
                }
                if im == 0.0 {
                    return if re < 0.0 {
                        Self::new(0.0, (-re).sqrt().copysign(im))
                    } else {
                        Self::new(re.abs().sqrt(), im)
                    };
                }
                // Scale before taking the magnitude to avoid overflow and underflow.
                let scale = re.abs().max(im.abs());
                let scaled = re.abs() / scale;
                let root = scale.sqrt() * ((scaled.hypot(im / scale) + scaled) * 0.5).sqrt();
                if re >= 0.0 {
                    Self::new(root, im / (2.0 * root))
                } else {
                    Self::new(im.abs() / (2.0 * root), root.copysign(im))
                }
            }

            fn reciprocal(self) -> Self {
                let Self { re, im } = self;
                if re == 0.0 && im == 0.0 {
                    return Self::new(<$type>::INFINITY.copysign(re), <$type>::NAN);
                }
                if re.is_infinite() && im.is_infinite() {
                    return Self::new(<$type>::NAN, <$type>::NAN);
                }
                Self::ONE / self
            }

            fn log(self) -> Self {
                self.ln()
            }

            fn precise_power(self, exponent: f64) -> Self {
                self.power(Self::from_f64(exponent))
            }
        }
    };
}

complex_power_math!(f32);
complex_power_math!(f64);

pub(super) fn scalar_power<T: NumericElement<OpMath: PowerMath>>(
    base: T,
    exponent: ScalarValue,
) -> T {
    let (re, im) = exponent.parts_f64();
    if im == 0.0 {
        if re == 0.0 {
            return T::ONE;
        }
        if re == 1.0 {
            return base;
        }
        if T::DTYPE != DType::F16 {
            match re {
                0.5 => return Root::Sqrt.evaluate(base),
                -0.5 => return Root::Rsqrt.evaluate(base),
                -1.0 => return Root::Reciprocal.evaluate(base),
                2.0 => return base * base,
                3.0 => return base * base * base,
                -2.0 => return Root::Reciprocal.evaluate(base * base),
                _ => {}
            }
        }
        if matches!(T::DTYPE, DType::F32 | DType::F64) {
            return T::from_opmath(base.to_opmath().precise_power(re));
        }
    }
    T::from_opmath(base.to_opmath().power(T::from_scalar(exponent).to_opmath()))
}

fn scalar_log(base: ScalarValue, dtype: DType) -> ScalarValue {
    let (re, im) = base.parts_f64();
    if dtype.is_complex() {
        Complex::new(re, im).ln().to_scalar()
    } else {
        ScalarValue::Float(re.ln())
    }
}

impl Root {
    fn evaluate<T: NumericElement<OpMath: PowerMath>>(self, input: T) -> T {
        let input = input.to_opmath();
        T::from_opmath(match self {
            Self::Sqrt => input.sqrt(),
            Self::Rsqrt => T::from_opmath(input.sqrt()).to_opmath().reciprocal(),
            Self::Reciprocal => input.reciprocal(),
        })
    }

    fn gradient<T: NumericElement<OpMath: PowerMath>>(self, grad: T, result: T) -> T {
        match self {
            Self::Sqrt => grad / (T::from_f64(2.0) * result.conjugate()),
            Self::Rsqrt => {
                let cube = scalar_power(result, ScalarValue::Integer(3));
                (T::from_f64(-0.5) * grad) * cube.conjugate()
            }
            Self::Reciprocal => -grad * (result * result).conjugate(),
        }
    }
}

struct PowerPullback<T> {
    terms: Vec<(usize, Option<T>)>,
    len: usize,
}

impl<T: NumericElement> PowerPullback<T> {
    fn new(len: usize, output_len: usize) -> Self {
        Self {
            terms: Vec::with_capacity(output_len),
            len,
        }
    }

    fn apply(&self, gradient: &[T]) -> Vec<T> {
        let mut values = vec![T::OpMath::ZERO; self.len];
        for (&grad, &(index, factor)) in gradient.iter().zip(&self.terms) {
            if let Some(factor) = factor {
                values[index] += (grad * factor).to_opmath();
            }
        }
        values.into_iter().map(T::from_opmath).collect()
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn root(&self, layout: Layout, op: Root) -> Self
    where
        T::OpMath: PowerMath,
    {
        self.unary_in_layout(
            layout,
            UnarySaved::Output,
            move |input| op.evaluate(input),
            move |grad, output| op.gradient(grad, output),
        )
    }

    pub(super) fn floating_power(
        &self,
        exponent: &Self,
        layout: Layout,
        power: Power,
        decremented: Option<&Self>,
        saved: [SavedVersion; 2],
    ) -> Result<Self>
    where
        T::OpMath: PowerMath,
    {
        let mut values = vec![T::ZERO; layout.len];
        let constant = power.constant();
        let record = is_grad_enabled();
        let base_error = matches!(
            power,
            Power::Tensors {
                boolean_exponent: true
            }
        )
        .then_some("power base backward cannot subtract from a boolean exponent");
        let exp_error = power.exponent_backward_error(T::DTYPE);
        let track_base = record && self.requires_grad();
        let track_exp = record && exponent.requires_grad();
        let mut base_grad = (track_base && base_error.is_none())
            .then(|| PowerPullback::new(self.numel(), layout.len));
        let mut exp_grad = (track_exp && exp_error.is_none())
            .then(|| PowerPullback::new(exponent.numel(), layout.len));
        let base_log = match power {
            Power::Base(scalar) if exp_grad.is_some() => Some(scalar_log(scalar, T::DTYPE)),
            _ => None,
        };
        let decremented = decremented.map(Self::data);
        self.for_broadcast(exponent, &layout, |position, l, r, base, exponent| {
            let result = match constant {
                Some(true) => T::ONE,
                Some(false) => base,
                None => match power {
                    Power::Exponent(scalar) => scalar_power(base, scalar),
                    _ => T::from_opmath(base.to_opmath().power(exponent.to_opmath())),
                },
            };
            values[layout.position(position)] = result;
            if let Some(grad) = &mut base_grad {
                let factor = match power {
                    Power::Exponent(scalar) => {
                        let (re, im) = scalar.parts_f64();
                        (constant != Some(true)).then(|| {
                            let reduced = ScalarValue::Complex { re: re - 1.0, im };
                            multiply_scalar(scalar_power(base, reduced), scalar).conjugate()
                        })
                    }
                    _ => (exponent != T::ZERO).then(|| {
                        let lowered = decremented
                            .as_ref()
                            .map_or_else(|| exponent - T::ONE, |input| input[r]);
                        let lower_power = base.to_opmath().power(lowered.to_opmath());
                        (exponent * T::from_opmath(lower_power)).conjugate()
                    }),
                };
                grad.terms.push((l, factor));
            }
            if let Some(grad) = &mut exp_grad {
                let (re, im) = exponent.to_scalar().parts_f64();
                let zero_base = match power {
                    Power::Base(scalar) => {
                        scalar != ScalarValue::Bool(false) && scalar.parts_f64() == (0.0, 0.0)
                    }
                    _ => base == T::ZERO,
                };
                let factor = if zero_base && im == 0.0 && re >= 0.0 {
                    T::ZERO
                } else {
                    match base_log {
                        Some(log) => multiply_scalar(result, log),
                        None => result * T::from_opmath(base.to_opmath().log()),
                    }
                    .conjugate()
                };
                grad.terms.push((r, Some(factor)));
            }
            Ok(())
        })?;

        let versions = power.saved(&saved);
        let version_refs = versions.iter().collect::<Vec<_>>();
        let mut edges = Vec::new();
        if track_base {
            let edge = if let Some(grad) = base_grad {
                Edge::new(self, move |seed| grad.apply(seed))
            } else {
                Edge::unsupported(self, base_error.expect("tracked base lacks a derivative"))
            };
            edges.push(edge.saving_versions(&version_refs));
        }
        if track_exp {
            let storage = Storage::new(values.into());
            let mut edge = if let Some(grad) = exp_grad {
                Edge::new(exponent, move |seed| grad.apply(seed))
            } else {
                Edge::unsupported(
                    exponent,
                    exp_error.expect("tracked exponent lacks a derivative"),
                )
            }
            .saving_versions(&version_refs);
            edge.save_version(SavedVersion::new(&storage));
            edges.push(edge);
            Ok(Self::storage_node(storage, layout, true, None, edges))
        } else {
            Ok(Self::operation_with_layout(values.into(), layout, edges))
        }
    }
}
