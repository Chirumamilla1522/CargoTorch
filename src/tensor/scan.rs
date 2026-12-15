use std::rc::Rc;

use crate::{
    BFloat16, Complex32, Complex64, DType, Float16, NumericElement, NumericMath, ScalarValue,
    TensorElement,
};

use super::{axis::AxisLanes, CpuTensor, Edge, SavedVersion};

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_scan(&self, lanes: AxisLanes, product: bool) -> Self {
        let input = self.data();
        let mut output = vec![T::ZERO; lanes.len];
        for lane in lanes.lanes() {
            let mut prefix = i64::from(product);
            for i in lanes.positions(lane, lanes.width) {
                let value = input[i].to_scalar().integer();
                prefix = if product {
                    prefix.wrapping_mul(value)
                } else {
                    prefix.wrapping_add(value)
                };
                output[i] = T::from_scalar(ScalarValue::Integer(prefix));
            }
        }
        Self::operation(output.into(), self.shape().to_vec(), Vec::new())
    }

    pub(super) fn logarithmic_scan(&self, lanes: AxisLanes) -> Self {
        let input = self.data();
        let mut output = vec![T::ZERO; lanes.len];
        let complex = T::DTYPE.is_complex();
        for lane in lanes.lanes() {
            if complex {
                let mut prefix = Complex64::new(f64::NEG_INFINITY, 0.0);
                for i in lanes.positions(lane, lanes.width) {
                    prefix =
                        complex_logaddexp(Complex64::from_scalar(input[i].to_scalar()), prefix);
                    output[i] = cast(prefix);
                }
            } else {
                let mut prefix = f64::NEG_INFINITY;
                for i in lanes.positions(lane, lanes.width) {
                    prefix = real_logaddexp(float(input[i]), prefix);
                    if matches!(T::DTYPE, DType::F16 | DType::BF16) {
                        prefix = f64::from(prefix as f32);
                    }
                    output[i] = cast(prefix);
                }
            }
        }
        let values: Rc<[T]> = output.into();
        let saved = values.clone();
        let scalar = self.shape().is_empty();
        let edge = Edge::new(self, move |gradient| {
            if scalar {
                return gradient.to_vec();
            }
            if complex {
                complex_log_backward(lanes, &input, &saved, gradient)
            } else {
                real_log_backward(lanes, &input, &saved, gradient)
            }
        })
        .saving(&[self]);
        Self::operation_saving_output(values, self.shape().to_vec(), edge)
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn numeric_scan<A: NumericMath>(&self, lanes: AxisLanes, product: bool) -> Self {
        let input = self.data();
        let shape = self.shape().to_vec();
        let output = arithmetic_prefix::<T, A>(&input, lanes, product, shape.is_empty());
        if product {
            let saved = output.clone();
            let edge = Edge::new(self, move |gradient| {
                prefix_product_backward::<T, A>(lanes, &input, &saved, gradient)
            })
            .saving(&[self]);
            Self::operation_saving_output(output, shape, edge)
        } else {
            let edge = Edge::new(self, move |gradient| {
                reverse_sum::<T, T, A>(lanes, gradient)
            });
            Self::operation(output, shape, vec![edge])
        }
    }

    pub(super) fn scan_from<A: NumericMath, U: NumericElement>(
        &self,
        original: &CpuTensor<U>,
        lanes: AxisLanes,
        product: bool,
        error: Option<&'static str>,
    ) -> Self {
        let output =
            arithmetic_prefix::<T, A>(&self.data(), lanes, product, self.shape().is_empty());
        let shape = self.shape().to_vec();
        if !product {
            // PyTorch casts the incoming gradient to the input dtype before scanning.
            let edge = if U::DTYPE == DType::C32 && lanes.len != 0 && !shape.is_empty() {
                Edge::unsupported(
                    original,
                    "CPU complex32 cumsum backward requires an unsupported cumulative sum",
                )
            } else {
                Edge::cast(original, move |gradient: &[T]| match U::DTYPE {
                    DType::F16 | DType::BF16 => reverse_sum::<T, U, f32>(lanes, gradient),
                    DType::C64 | DType::C128 => reverse_sum::<T, U, Complex64>(lanes, gradient),
                    _ => reverse_sum::<T, U, f64>(lanes, gradient),
                })
            };
            return Self::operation(output, shape, vec![edge]);
        }

        let source_version = SavedVersion::new(&original.0.storage);
        let promoted = U::DTYPE.promote(T::DTYPE);
        let error = error.or_else(|| {
            (lanes.width > 1 && lanes.len > 1 && promoted == DType::C32)
                .then_some("CPU complex32 cumprod backward requires an unsupported cumulative sum")
        });
        let edge = if let Some(message) = error {
            Edge::unsupported(original, message)
        } else {
            let source = original.data();
            let saved = output.clone();
            Edge::cast(original, move |gradient: &[T]| {
                if lanes.width <= 1 || lanes.len <= 1 {
                    return gradient.iter().copied().map(cast::<U, T>).collect();
                }
                match promoted {
                    DType::F16 => mixed_product_backward::<T, U, Float16, f32>(
                        lanes, &source, &saved, gradient,
                    ),
                    DType::BF16 => mixed_product_backward::<T, U, BFloat16, f32>(
                        lanes, &source, &saved, gradient,
                    ),
                    DType::F32 => {
                        mixed_product_backward::<T, U, f32, f64>(lanes, &source, &saved, gradient)
                    }
                    DType::F64 => {
                        mixed_product_backward::<T, U, f64, f64>(lanes, &source, &saved, gradient)
                    }
                    DType::C64 => mixed_product_backward::<T, U, Complex32, Complex64>(
                        lanes, &source, &saved, gradient,
                    ),
                    DType::C128 => mixed_product_backward::<T, U, Complex64, Complex64>(
                        lanes, &source, &saved, gradient,
                    ),
                    _ => unreachable!("checked numeric scan gradient dtype"),
                }
            })
        }
        .saving_versions(&[&source_version]);
        Self::operation_saving_output(output, shape, edge)
    }
}

fn arithmetic_prefix<T: NumericElement, A: NumericMath>(
    input: &[T],
    lanes: AxisLanes,
    product: bool,
    scalar: bool,
) -> Rc<[T]> {
    let mut output = vec![T::ZERO; lanes.len];
    for lane in lanes.lanes() {
        let mut prefix = if product { A::ONE } else { A::ZERO };
        for i in lanes.positions(lane, lanes.width) {
            let value: A = cast(input[i]);
            prefix = if product {
                prefix * value
            } else {
                prefix + value
            };
            output[i] = cast(prefix);
        }
    }
    if scalar {
        output[0] = input[0];
    }
    output.into()
}

fn reverse_sum<T: NumericElement, U: NumericElement, A: NumericMath>(
    lanes: AxisLanes,
    gradient: &[T],
) -> Vec<U> {
    let mut result = vec![U::ZERO; lanes.len];
    for lane in lanes.lanes() {
        let mut suffix = A::ZERO;
        for i in lanes.positions(lane, lanes.width).rev() {
            suffix += cast(cast::<U, T>(gradient[i]));
            result[i] = cast(suffix);
        }
    }
    result
}

fn mixed_product_backward<
    T: NumericElement,
    U: NumericElement,
    W: NumericElement,
    A: NumericMath,
>(
    lanes: AxisLanes,
    input: &[U],
    output: &[T],
    gradient: &[T],
) -> Vec<U> {
    let input: Vec<W> = input.iter().copied().map(cast).collect();
    let output: Vec<W> = output.iter().copied().map(cast).collect();
    let gradient: Vec<W> = gradient
        .iter()
        .copied()
        .map(|value| cast(cast::<U, T>(value)))
        .collect();
    prefix_product_backward::<W, A>(lanes, &input, &output, &gradient)
        .into_iter()
        .map(cast)
        .collect()
}

fn prefix_product_backward<T: NumericElement, A: NumericMath>(
    lanes: AxisLanes,
    input: &[T],
    output: &[T],
    gradient: &[T],
) -> Vec<T> {
    if lanes.width <= 1 {
        return gradient.to_vec();
    }
    let mut result = vec![T::ZERO; lanes.len];
    for lane in lanes.lanes() {
        let first_zero = lanes
            .positions(lane, lanes.width)
            .position(|i| input[i] == T::ZERO);
        let prefix_width = first_zero.unwrap_or(lanes.width);
        let mut suffix = A::ZERO;
        for i in lanes.positions(lane, lanes.width).take(prefix_width).rev() {
            let term = T::from_opmath(output[i].to_opmath().conjugate() * gradient[i].to_opmath());
            suffix += cast(term);
            let rounded = cast::<T, A>(suffix).to_opmath();
            result[i] = T::from_opmath(rounded / input[i].to_opmath().conjugate());
        }
        if let Some(zero) = first_zero {
            let mut tail = lanes.positions(lane, lanes.width).skip(zero);
            let at_zero = tail.next().expect("first zero is on the lane");
            let before_zero = if zero == 0 {
                T::OpMath::ONE
            } else {
                let preceding = lanes
                    .positions(lane, lanes.width)
                    .nth(zero - 1)
                    .expect("preceding element");
                output[preceding].to_opmath().conjugate()
            };
            let mut partial_product = A::ONE;
            let mut zero_grad: A = cast(gradient[at_zero]);
            for i in tail.take_while(|&i| input[i] != T::ZERO) {
                partial_product = partial_product * cast(input[i].conjugate());
                let rounded = cast::<T, A>(partial_product).to_opmath();
                zero_grad += cast(T::from_opmath(rounded * gradient[i].to_opmath()));
            }
            result[at_zero] = T::from_opmath(before_zero * cast::<T, A>(zero_grad).to_opmath());
        }
    }
    result
}

fn cast<U: TensorElement, T: TensorElement>(value: T) -> U {
    U::from_scalar(value.to_scalar())
}

fn float<T: TensorElement>(value: T) -> f64 {
    cast(value)
}

fn real_logaddexp(left: f64, right: f64) -> f64 {
    if left.is_nan() || right.is_nan() {
        f64::NAN
    } else if left == right && left.is_infinite() {
        left
    } else {
        (left.min(right) - left.max(right)).exp().ln_1p() + left.max(right)
    }
}

fn complex_logaddexp(left: Complex64, right: Complex64) -> Complex64 {
    if left.re.is_nan() || left.im.is_nan() || right.re.is_nan() || right.im.is_nan() {
        return Complex64::new(f64::NAN, f64::NAN);
    }
    let (small, large) = if left.re < right.re {
        (left, right)
    } else {
        (right, left)
    };
    if small.re == large.re && small.re.is_infinite() {
        if small.re.is_sign_negative() {
            return small;
        }
        return (small.exp() + large.exp()).ln();
    }
    let z = (small - large).exp();
    let angle = z.im.atan2(1.0 + z.re);
    let magnitude = if z.abs() < 0.5 {
        let remainder = z.re * (2.0 + z.re) + z.im * z.im;
        if remainder == 0.0 {
            z.re
        } else {
            0.5 * remainder.ln_1p()
        }
    } else {
        (1.0 + z.re).hypot(z.im).ln()
    };
    Complex64::new(magnitude, angle) + large
}

fn real_log_backward<T: TensorElement>(
    lanes: AxisLanes,
    input: &[T],
    output: &[T],
    gradient: &[T],
) -> Vec<T> {
    let lowest = match T::DTYPE {
        DType::F16 => -65504.0,
        DType::BF16 => -f64::from(f32::from_bits(0x7f7f_0000)),
        DType::F32 => f64::from(f32::MIN),
        _ => f64::MIN,
    };
    let round = |value| float(cast::<T, f64>(value));
    let mut result = vec![T::ZERO; input.len()];
    for lane in lanes.lanes() {
        let mut positive = f64::NEG_INFINITY;
        let mut negative = f64::NEG_INFINITY;
        for i in lanes.positions(lane, lanes.width).rev() {
            let value = float(input[i]);
            let grad = float(gradient[i]);
            let log_abs = round(grad.abs().ln());
            let output = float(output[i]);
            let positive_term = round((if grad > 0.0 { log_abs } else { lowest }) - output);
            let negative_term = round((if grad < 0.0 { log_abs } else { lowest }) - output);
            positive = real_logaddexp(positive_term, positive);
            negative = real_logaddexp(negative_term, negative);
            if matches!(T::DTYPE, DType::F16 | DType::BF16) {
                positive = f64::from(positive as f32);
                negative = f64::from(negative as f32);
            }
            let pos = round(round(round(positive) + value).exp());
            let neg = round(round(round(negative) + value).exp());
            result[i] = cast(pos - neg);
        }
    }
    result
}

fn complex_log_backward<T: TensorElement>(
    lanes: AxisLanes,
    input: &[T],
    output: &[T],
    gradient: &[T],
) -> Vec<T> {
    let round = |value| cast::<Complex64, T>(cast::<T, Complex64>(value));
    let mut result = vec![T::ZERO; input.len()];
    for lane in lanes.lanes() {
        let mut suffix = Complex64::new(f64::NEG_INFINITY, 0.0);
        for i in lanes.positions(lane, lanes.width).rev() {
            let value: Complex64 = cast(input[i]);
            let grad: Complex64 = cast(gradient[i]);
            let term = round(round(grad.conj().ln()) - cast::<Complex64, T>(output[i]));
            suffix = complex_logaddexp(term, suffix);
            result[i] = cast(round(round(suffix) + value).exp().conj());
        }
    }
    result
}
