use std::rc::Rc;

use crate::{
    is_grad_enabled, BFloat16, Complex, DType, Float16, FloatElement, NumericElement, NumericMath,
    ScalarValue, TensorElement,
};

use super::{
    layout::Layout,
    power::{scalar_power, PowerMath},
    reduction::ReductionPlan,
    CpuTensor, Edge, SavedVersion,
};

pub(super) const COMPLEX_HALF_NORM_BACKWARD: &str =
    "CPU order-two norm backward requires complex division for complex32";

/// Vector norm accumulation and its lane-wise pullback.
#[derive(Clone, Copy)]
enum NormOrder {
    Zero,
    One,
    Two,
    Maximum,
    Minimum,
    Power(f64),
}

impl NormOrder {
    fn new(order: f64) -> Self {
        match order {
            0.0 => Self::Zero,
            1.0 => Self::One,
            2.0 => Self::Two,
            f64::INFINITY => Self::Maximum,
            f64::NEG_INFINITY => Self::Minimum,
            order => Self::Power(order),
        }
    }

    fn identity<M: NormReal>(self) -> M {
        if matches!(self, Self::Minimum) {
            M::from_f64(f64::INFINITY)
        } else {
            M::ZERO
        }
    }

    fn reduce<M: NormReal>(self, total: M, magnitude: M) -> M {
        match self {
            Self::Zero => total + M::from_f64(f64::from(u8::from(magnitude != M::ZERO))),
            Self::One => total + magnitude,
            Self::Two => total + magnitude * magnitude,
            Self::Minimum if magnitude.is_nan() || magnitude < total => magnitude,
            Self::Maximum if magnitude.is_nan() || magnitude > total => magnitude,
            Self::Minimum | Self::Maximum => total,
            Self::Power(order) => total + magnitude.power(M::from_f64(order)),
        }
    }

    fn finish<M: NormReal>(self, total: M) -> M {
        match self {
            Self::Two => total.sqrt(),
            Self::Power(order) => total.power(M::ONE / M::from_f64(order)),
            _ => total,
        }
    }
}

pub(super) trait NormReal: FloatElement<OpMath = Self> + PowerMath {}
impl NormReal for f32 {}
impl NormReal for f64 {}

fn components<T: TensorElement, M: NormReal>(value: T) -> Complex<M> {
    let (re, im) = value.to_scalar().parts_f64();
    Complex::new(M::from_f64(re), M::from_f64(im))
}

fn from_components<T: TensorElement, M: NormReal>(value: Complex<M>) -> T {
    T::from_scalar(ScalarValue::Complex {
        re: value.re.into(),
        im: value.im.into(),
    })
}

fn magnitude<T: TensorElement, M: NormReal>(value: T) -> M {
    let Complex { re, im } = components::<_, M>(value);
    if T::DTYPE.is_complex() {
        re.hypot(im)
    } else if re == M::ZERO {
        M::ZERO
    } else if re < M::ZERO {
        -re
    } else {
        re
    }
}

fn input_magnitude<T: TensorElement, M: NormReal>(value: T) -> f64 {
    match T::DTYPE {
        DType::C32 => f64::from(Float16::from_f32(magnitude::<_, f32>(value))),
        DType::C64 => f64::from(magnitude::<_, f32>(value)),
        _ => magnitude::<_, M>(value).into(),
    }
}

fn real_power<T: TensorElement, M: NormReal>(value: f64, order: f64) -> M {
    let exponent = ScalarValue::Float(order);
    let result = match T::DTYPE {
        DType::C32 | DType::F16 => {
            f64::from(scalar_power(Float16::from_f32(value as f32), exponent))
        }
        DType::BF16 => f64::from(scalar_power(BFloat16::from_f32(value as f32), exponent)),
        DType::C64 | DType::F32 => f64::from(scalar_power(value as f32, exponent)),
        _ => scalar_power(value, exponent),
    };
    M::from_f64(result)
}

fn sign<T: TensorElement, M: NormReal>(value: T, input: Complex<M>) -> Complex<M> {
    if !T::DTYPE.is_complex() {
        return Complex::new(
            if input.re > M::ZERO {
                M::ONE
            } else if input.re < M::ZERO {
                -M::ONE
            } else {
                M::ZERO
            },
            M::ZERO,
        );
    }
    if value == T::ZERO {
        return Complex::new(M::ZERO, M::ZERO);
    }
    let length = magnitude::<T, M>(value);
    round_components::<T, M>(Complex::new(input.re / length, input.im / length))
}

fn round_components<T: TensorElement, M: NormReal>(value: Complex<M>) -> Complex<M> {
    components(from_components::<T, M>(value))
}

fn scale<T: TensorElement, M: NormReal>(value: Complex<M>, scalar: M) -> Complex<M> {
    if T::DTYPE.is_complex() {
        value * Complex::new(scalar, M::ZERO)
    } else {
        Complex::new(value.re * scalar, M::ZERO)
    }
}

fn norm_derivative<T: NumericElement, R: FloatElement<OpMath: NormReal>>(
    order: NormOrder,
    value: T,
    seed: R,
    norm: R,
    ties: usize,
) -> Complex<R::OpMath> {
    let up = seed.to_opmath();
    let out = norm.to_opmath();
    let x = components::<_, R::OpMath>(value);
    let zero = R::OpMath::ZERO;
    let same_precision = T::DTYPE == R::DTYPE
        || matches!(
            (T::DTYPE, R::DTYPE),
            (DType::C32, DType::F16) | (DType::C64, DType::F32) | (DType::C128, DType::F64)
        );
    let stage = |value| {
        if same_precision {
            round_components::<T, _>(value)
        } else {
            value
        }
    };
    match order {
        NormOrder::Zero => unreachable!("order zero has no input gradient"),
        NormOrder::One => scale::<T, _>(sign(value, x), up),
        NormOrder::Two => {
            let ratio = if norm == R::ZERO {
                Complex::new(zero, zero)
            } else if T::DTYPE.is_complex() {
                x / Complex::new(out, zero)
            } else {
                Complex::new(x.re / out, zero)
            };
            scale::<T, _>(stage(ratio), up)
        }
        NormOrder::Maximum | NormOrder::Minimum => {
            let magnitude = input_magnitude::<T, R::OpMath>(value);
            let selected = magnitude == out.into() || magnitude.is_nan();
            let average = R::from_opmath(up / R::OpMath::from_f64(ties as f64)).to_opmath();
            let factor = average * R::OpMath::from_f64(f64::from(u8::from(selected)));
            scale::<T, _>(sign(value, x), factor)
        }
        NormOrder::Power(p) => {
            let magnitude = input_magnitude::<T, R::OpMath>(value);
            if p < 1.0 {
                let direction = sign(value, x);
                let power = if value == T::ZERO {
                    zero
                } else {
                    real_power::<T, _>(magnitude, p - 1.0)
                };
                let scaled = round_components::<T, _>(scale::<T, _>(direction, power));
                let seeded = stage(scale::<T, _>(scaled, up));
                scale::<T, _>(
                    seeded,
                    scalar_power(norm, ScalarValue::Float(1.0 - p)).to_opmath(),
                )
            } else {
                let (base, power) = if p < 2.0 {
                    (sign(value, x), p - 1.0)
                } else {
                    (x, p - 2.0)
                };
                let scaled = round_components::<T, _>(scale::<T, _>(
                    base,
                    real_power::<T, _>(magnitude, power),
                ));
                let factor = if norm == R::ZERO {
                    zero
                } else {
                    let power = scalar_power(norm, ScalarValue::Float(p - 1.0));
                    (seed / power).to_opmath()
                };
                scale::<T, _>(scaled, factor)
            }
        }
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn vector_norm_to<R: FloatElement<OpMath: NormReal>>(
        &self,
        plan: ReductionPlan,
        order: f64,
        extra_saved: &[SavedVersion],
    ) -> CpuTensor<R> {
        let order = NormOrder::new(order);
        let layout = plan.layout();
        let data = self.data();
        let output: Rc<[R]> = norm_lanes(&data, &plan, order).into();
        if !is_grad_enabled() || !self.requires_grad() {
            return CpuTensor::operation_with_layout(output, layout, Vec::new());
        }

        let edge = if matches!(order, NormOrder::Zero) {
            Edge::no_gradient(self)
        } else if T::DTYPE == DType::C32 && matches!(order, NormOrder::Two) {
            Edge::unsupported(self, COMPLEX_HALF_NORM_BACKWARD)
        } else {
            let norms = output.clone();
            let ties = norm_ties(&data, &plan, order, &norms);
            Edge::cast(self, move |seeds: &[R]| {
                data.iter()
                    .enumerate()
                    .map(|(index, &value)| {
                        let lane = plan.lane(index);
                        from_components(norm_derivative(
                            order,
                            value,
                            seeds[lane],
                            norms[lane],
                            ties.get(lane).copied().unwrap_or(0),
                        ))
                    })
                    .collect()
            })
        };
        let version = SavedVersion::new(&self.0.storage);
        let versions: Vec<_> = std::iter::once(&version).chain(extra_saved).collect();
        CpuTensor::operation_saving_output_layout(
            output,
            layout,
            vec![edge.saving_versions(&versions)],
        )
    }

    pub(super) fn renorm_with<F: NormReal, B: NormReal>(
        &self,
        layout: Layout,
        plan: ReductionPlan,
        order: f64,
        maxnorm: f64,
    ) -> Self {
        let order = NormOrder::new(order);
        let data = self.data();
        let norms: Vec<F> = norm_lanes(&data, &plan, order);
        let maximum = F::from_f64(maxnorm);
        let values: Rc<[T]> = data
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let norm = norms[plan.lane(i)];
                let factor = if norm > maximum {
                    maximum / (norm + F::from_f64(1e-7))
                } else {
                    F::ONE
                };
                value * T::from_f64(factor.into())
            })
            .collect();
        if !is_grad_enabled() || !self.requires_grad() {
            return Self::operation_with_layout(values, layout, Vec::new());
        }
        let edge = Edge::new(self, move |gradient| {
            renorm_backward::<T, B>(&data, gradient, &plan, order, maxnorm)
        })
        .saving(&[self]);
        Self::operation_with_layout(values, layout, vec![edge])
    }
}

fn norm_lanes<T: TensorElement, R: FloatElement<OpMath: NormReal>>(
    data: &[T],
    plan: &ReductionPlan,
    order: NormOrder,
) -> Vec<R> {
    if data.is_empty() {
        return vec![R::ZERO; plan.len];
    }
    let mut values = vec![order.identity::<R::OpMath>(); plan.len];
    for (index, &input) in data.iter().enumerate() {
        let lane = plan.lane(index);
        let mag = magnitude::<T, R::OpMath>(input);
        values[lane] = if plan.width == 1 && !matches!(order, NormOrder::Zero) {
            mag
        } else {
            order.reduce(values[lane], mag)
        };
    }
    values
        .into_iter()
        .map(|value| {
            R::from_opmath(if plan.width == 1 {
                value
            } else {
                order.finish(value)
            })
        })
        .collect()
}

fn renorm_backward<T: NumericElement, R: NormReal>(
    data: &[T],
    seeds: &[T],
    plan: &ReductionPlan,
    order: NormOrder,
    maxnorm: f64,
) -> Vec<T> {
    let norms: Vec<R> = norm_lanes(data, plan, order);
    let ties = norm_ties(data, plan, order, &norms);
    let mut seed_norm = vec![R::ZERO; plan.len];
    for (i, (&value, &seed)) in data.iter().zip(seeds).enumerate() {
        let product = value.conjugate() * seed;
        seed_norm[plan.lane(i)] += R::from_f64(product.to_scalar().parts_f64().0);
    }
    let maximum = R::from_f64(maxnorm);
    data.iter()
        .zip(seeds)
        .enumerate()
        .map(|(i, (&value, &seed))| {
            let lane = plan.lane(i);
            let norm = norms[lane];
            if norm > maximum {
                let inv = R::ONE / (norm + R::from_f64(1e-7));
                let derivative = norm_derivative(
                    order,
                    value,
                    seed_norm[lane],
                    norm,
                    ties.get(lane).copied().unwrap_or(0),
                );
                let projected = components::<_, R>(seed) - scale::<T, _>(derivative, inv);
                from_components(scale::<T, _>(projected, maximum * inv))
            } else {
                seed
            }
        })
        .collect()
}

fn norm_ties<T: TensorElement, R: FloatElement<OpMath: NormReal>>(
    data: &[T],
    plan: &ReductionPlan,
    order: NormOrder,
    norms: &[R],
) -> Vec<usize> {
    if !matches!(order, NormOrder::Maximum | NormOrder::Minimum) {
        return Vec::new();
    }
    let mut ties = vec![0; plan.len];
    for (index, &value) in data.iter().enumerate() {
        let lane = plan.lane(index);
        let abs = input_magnitude::<T, R::OpMath>(value);
        if abs == norms[lane].to_opmath().into() || abs.is_nan() {
            ties[lane] += 1;
        }
    }
    ties
}
