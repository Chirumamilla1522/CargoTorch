use std::rc::Rc;

use crate::{
    numel, DType, Error, FloatMath, NumericElement, NumericMath, Result, ScalarValue, TensorElement,
};

use super::{
    axis::{axis_mask, normalize_axis},
    broadcast_index,
    layout::{dense_strides, Layout},
    CpuTensor, Edge, SavedVersion,
};

/// Output geometry and a map from logical input positions to reduction lanes.
pub(super) struct ReductionPlan {
    input_shape: Vec<usize>,
    output_strides: Vec<usize>,
    pub shape: Vec<usize>,
    pub len: usize,
    pub width: usize,
    empty_lane: bool,
}

impl ReductionPlan {
    pub fn new(
        shape: &[usize],
        dims: Option<&[isize]>,
        keepdim: bool,
        empty_means_all: bool,
    ) -> Result<Self> {
        let all_dims = dims.is_none_or(|axes| empty_means_all && axes.is_empty());
        let reduced = if all_dims {
            vec![true; shape.len()]
        } else {
            axis_mask(dims.expect("explicit reduction axes"), shape.len())?
        };
        let mut output_shape = Vec::with_capacity(shape.len());
        let mut output_axes = Vec::with_capacity(shape.len());
        let mut reduced_sizes = Vec::new();
        for (axis, &size) in shape.iter().enumerate() {
            if reduced[axis] {
                reduced_sizes.push(size);
                if keepdim {
                    output_shape.push(1);
                }
                output_axes.push(None);
            } else {
                output_axes.push(Some(output_shape.len()));
                output_shape.push(size);
            }
        }

        let len = numel(&output_shape)?;
        let strides = dense_strides(&output_shape);
        let output_strides = output_axes
            .into_iter()
            .map(|axis| axis.map_or(0, |axis| strides[axis]))
            .collect();

        Ok(Self {
            input_shape: shape.to_vec(),
            output_strides,
            shape: output_shape,
            len,
            width: if len == 0 { 0 } else { numel(&reduced_sizes)? },
            empty_lane: reduced_sizes.contains(&0),
        })
    }

    pub fn require_nonempty_lanes(&self) -> Result<()> {
        if self.empty_lane {
            return Err(Error::InvalidArgument(
                "reduction axis is empty and the operation has no identity",
            ));
        }
        Ok(())
    }

    pub fn layout(&self) -> Layout {
        Layout::dense(self.shape.clone(), self.len)
    }

    pub fn check_capacity(&self, item_size: usize) -> Result<()> {
        self.len
            .checked_mul(item_size)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .map(|_| ())
            .ok_or(Error::ShapeOverflow)
    }

    pub fn lane(&self, index: usize) -> usize {
        if self.len == 1 {
            0
        } else if self.width == 1 {
            index
        } else {
            broadcast_index(index, &self.input_shape, &self.output_strides)
        }
    }

    fn axis_index(&self, dim: Option<isize>) -> Result<impl Fn(usize) -> i64> {
        let (stride, size) = match dim {
            Some(dim) => {
                let axis = normalize_axis(dim, self.input_shape.len().max(1))?;
                let stride = dense_strides(&self.input_shape)
                    .get(axis)
                    .copied()
                    .unwrap_or(1);
                (stride, self.input_shape.get(axis).copied().unwrap_or(1))
            }
            None => (1, usize::MAX),
        };
        Ok(move |index| ((index / stride) % size) as i64)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arithmetic {
    Sum,
    Mean,
    Product,
    ProductDim,
    NanSum,
    NanMean,
}

impl Arithmetic {
    pub fn saves_input(self) -> bool {
        self.is_product() || self.ignores_nan()
    }

    pub fn is_product(self) -> bool {
        matches!(self, Self::Product | Self::ProductDim)
    }

    fn ignores_nan(self) -> bool {
        matches!(self, Self::NanSum | Self::NanMean)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Truth {
    All,
    Any,
    Count,
}

#[derive(Clone, Copy)]
pub(super) enum Extreme {
    Min,
    Max,
}

pub(super) const AMINMAX_BACKWARD: &str = "derivative for aminmax is unsupported";

impl Extreme {
    fn replaces<T: TensorElement>(self, candidate: T, incumbent: T) -> bool {
        let candidate = candidate.to_scalar();
        let incumbent = incumbent.to_scalar();
        match (candidate, incumbent) {
            (ScalarValue::Float(a), ScalarValue::Float(b)) => {
                !b.is_nan() && (a.is_nan() || self.prefers(a, b))
            }
            (a, b) => self.prefers(a.integer(), b.integer()),
        }
    }

    fn prefers<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Min => a < b,
            Self::Max => a > b,
        }
    }
}

pub(super) fn is_nan<T: TensorElement>(value: T) -> bool {
    match value.to_scalar() {
        ScalarValue::Float(value) => value.is_nan(),
        ScalarValue::Complex { re, im } => re.is_nan() || im.is_nan(),
        _ => false,
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_reduce(&self, plan: ReductionPlan, op: Arithmetic) -> Result<Self> {
        let product = op.is_product();
        let identity = i64::from(product);
        let mut output = vec![identity; plan.len];
        for (i, &value) in self.data().iter().enumerate() {
            let accumulator = &mut output[plan.lane(i)];
            let value = value.to_scalar().integer();
            *accumulator = if product {
                accumulator.wrapping_mul(value)
            } else {
                accumulator.wrapping_add(value)
            };
        }
        let output = output
            .into_iter()
            .map(|value| T::from_scalar(ScalarValue::Integer(value)));
        Self::new(output.collect(), &plan.shape, false)
    }

    pub(super) fn truth_reduce<U: TensorElement>(
        &self,
        plan: ReductionPlan,
        op: Truth,
    ) -> Result<CpuTensor<U>> {
        let mut output = vec![i64::from(matches!(op, Truth::All)); plan.len];
        for (i, &value) in self.data().iter().enumerate() {
            let accumulator = &mut output[plan.lane(i)];
            let nonzero = i64::from(value != T::ZERO);
            *accumulator = match op {
                Truth::All => *accumulator & nonzero,
                Truth::Any => *accumulator | nonzero,
                Truth::Count => *accumulator + nonzero,
            };
        }
        let output = output
            .into_iter()
            .map(|value| U::from_scalar(ScalarValue::Integer(value)));
        CpuTensor::new(output.collect(), &plan.shape, false)
    }

    pub(super) fn extreme_reduce(&self, plan: ReductionPlan, op: Extreme, match_nan: bool) -> Self {
        let (values, _) = self.extreme_winners(&plan, op);
        let output: Rc<[T]> = values.into();
        let saved = output.clone();
        let input = self.clone();
        let shape = plan.shape.clone();
        let edge = Edge::new(self, move |gradient| {
            let values = input.data();
            let matches =
                |value, best| value == best || (match_nan && is_nan(value) && is_nan(best));
            let mut ties = vec![0usize; plan.len];
            for (i, &value) in values.iter().enumerate() {
                let lane = plan.lane(i);
                ties[lane] += usize::from(matches(value, saved[lane]));
            }
            values
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    let lane = plan.lane(i);
                    let matches = matches(value, saved[lane]);
                    // The dimensional reductions use a literal multiply by the mask,
                    // so a NaN extremum (zero matching elements) yields NaN gradients.
                    let scaled = gradient[lane].divide_count(ties[lane]);
                    if matches {
                        scaled
                    } else if !match_nan {
                        match scaled.to_scalar() {
                            ScalarValue::Float(value) => {
                                T::from_scalar(ScalarValue::Float(value * 0.0))
                            }
                            _ => T::ZERO,
                        }
                    } else {
                        T::ZERO
                    }
                })
                .collect()
        })
        .saving(&[self]);
        Self::operation_saving_output(output, shape, edge)
    }

    pub(super) fn arg_reduce(
        &self,
        plan: ReductionPlan,
        op: Extreme,
        dim: Option<isize>,
    ) -> Result<CpuTensor<i64>> {
        let (_, winners) = self.extreme_winners(&plan, op);
        let index = plan.axis_index(dim)?;
        CpuTensor::new(winners.into_iter().map(index).collect(), &plan.shape, false)
    }

    pub(super) fn aminmax_reduce(&self, plan: ReductionPlan) -> (Self, Self) {
        let mut output = vec![None; plan.len];
        for (i, &value) in self.data().iter().enumerate() {
            let lane = &mut output[plan.lane(i)];
            match lane {
                Some((min, max)) => {
                    if Extreme::Min.replaces(value, *min) {
                        *min = value;
                    }
                    if Extreme::Max.replaces(value, *max) {
                        *max = value;
                    }
                }
                None => *lane = Some((value, value)),
            }
        }
        let (min, max): (Vec<T>, Vec<T>) = output
            .into_iter()
            .map(|pair| pair.expect("validated nonempty reduction lane"))
            .unzip();
        let result = |values: Vec<T>| {
            Self::operation(
                values.into(),
                plan.shape.clone(),
                vec![Edge::unsupported(self, AMINMAX_BACKWARD)],
            )
        };
        (result(min), result(max))
    }

    pub(super) fn indexed_extreme(
        &self,
        plan: ReductionPlan,
        op: Extreme,
        dim: isize,
    ) -> Result<(Self, CpuTensor<i64>)> {
        let (values, winners) = self.extreme_winners(&plan, op);
        let index = plan.axis_index(Some(dim))?;
        let indices = CpuTensor::new(
            winners.iter().copied().map(index).collect(),
            &plan.shape,
            false,
        )?;
        let saved = SavedVersion::new(&indices.0.storage);
        let size = self.numel();
        let edge = Edge::new(self, move |gradient| {
            let mut result = vec![T::ZERO; size];
            for (&index, &gradient) in winners.iter().zip(gradient) {
                result[index] = gradient;
            }
            result
        })
        .saving_versions(&[&saved]);
        Ok((
            Self::operation(values.into(), plan.shape, vec![edge]),
            indices,
        ))
    }

    fn extreme_winners(&self, plan: &ReductionPlan, op: Extreme) -> (Vec<T>, Vec<usize>) {
        let mut output = vec![T::ZERO; plan.len];
        let mut winners = vec![usize::MAX; plan.len];
        for (i, &value) in self.data().iter().enumerate() {
            let lane = plan.lane(i);
            if winners[lane] == usize::MAX || op.replaces(value, output[lane]) {
                output[lane] = value;
                winners[lane] = i;
            }
        }
        (output, winners)
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn numeric_reduce(
        &self,
        plan: ReductionPlan,
        op: Arithmetic,
        source: &SavedVersion,
    ) -> Self {
        if op.is_product() {
            return self.product(plan, source, op == Arithmetic::Product);
        }
        let widened_sum = op == Arithmetic::Sum
            && matches!(T::DTYPE, DType::F16 | DType::BF16 | DType::F32 | DType::C64);
        let mut output = vec![T::OpMath::ZERO; plan.len];
        let mut valid = (op == Arithmetic::NanMean).then(|| vec![0usize; plan.len]);
        if widened_sum {
            let mut sums = vec![(0.0, 0.0); plan.len];
            for (index, &value) in self.data().iter().enumerate() {
                let (re, im) = value.to_scalar().parts_f64();
                let total = &mut sums[plan.lane(index)];
                total.0 += re;
                total.1 += im;
            }
            for (output, (re, im)) in output.iter_mut().zip(sums) {
                *output = T::OpMath::from_scalar(ScalarValue::Complex { re, im });
            }
        } else {
            for (i, &value) in self.data().iter().enumerate() {
                if !(op.ignores_nan() && is_nan(value)) {
                    let lane = plan.lane(i);
                    output[lane] += value.to_opmath();
                    if let Some(counts) = &mut valid {
                        counts[lane] += 1;
                    }
                }
            }
        }
        if op == Arithmetic::Mean {
            let count = T::OpMath::from_f64(plan.width as f64);
            for value in &mut output {
                *value /= count;
            }
        } else if let Some(counts) = &valid {
            for (sum, &count) in output.iter_mut().zip(counts) {
                // nanmean divides the stored nansum by the count, including the
                // intermediate rounding for half and bfloat16 outputs.
                *sum = T::from_opmath(*sum).to_opmath() / T::OpMath::from_f64(count as f64);
            }
        }
        let input = self.clone();
        let shape = plan.shape.clone();
        let mut edge = Edge::new(self, move |gradient| {
            let values = op.ignores_nan().then(|| input.data());
            let mean_count = T::OpMath::from_f64(plan.width as f64);
            (0..input.numel())
                .map(|i| {
                    let lane = plan.lane(i);
                    let gradient = gradient[lane];
                    let reduced = if op == Arithmetic::Mean {
                        T::from_opmath(gradient.to_opmath() / mean_count)
                    } else if let Some(valid) = &valid {
                        T::from_opmath(
                            gradient.to_opmath() / T::OpMath::from_f64(valid[lane] as f64),
                        )
                    } else {
                        gradient
                    };
                    if values.as_ref().is_some_and(|values| is_nan(values[i])) {
                        // nansum multiplies by a non-NaN mask. A nanmean lane
                        // with no valid values receives an infinite upstream gradient.
                        T::from_opmath(reduced.to_opmath() * T::OpMath::ZERO)
                    } else {
                        reduced
                    }
                })
                .collect()
        });
        if op.saves_input() {
            edge.save_version(source.clone());
        }
        let values = output.into_iter().map(T::from_opmath).collect();
        Self::operation(values, shape, vec![edge])
    }

    fn product(&self, plan: ReductionPlan, source: &SavedVersion, whole: bool) -> Self {
        let input = self.data();
        let mut values = vec![T::OpMath::ONE; plan.len];
        for (i, &value) in input.iter().enumerate() {
            let lane = plan.lane(i);
            values[lane] = values[lane] * value.to_opmath();
        }
        let output: Rc<[T]> = values.into_iter().map(T::from_opmath).collect();
        let saved = output.clone();
        let shape = plan.shape.clone();
        let scalar = self.shape().is_empty();
        let edge = Edge::new(self, move |gradient| {
            if scalar {
                return gradient.to_vec();
            }
            let zeros = input
                .iter()
                .filter(|&&value| value == T::ZERO)
                .take(2)
                .count();
            if whole && zeros > 1 {
                return vec![T::ZERO; input.len()];
            }
            if zeros != 0 {
                // Exclusive prefix and suffix products keep zeros out of denominators.
                let mut accumulator = vec![T::OpMath::ONE; plan.len];
                let mut prefix = Vec::with_capacity(input.len());
                for (i, &value) in input.iter().enumerate() {
                    let lane = plan.lane(i);
                    prefix.push(accumulator[lane]);
                    accumulator[lane] = accumulator[lane] * value.to_opmath();
                }
                accumulator.fill(T::OpMath::ONE);
                for (i, &value) in input.iter().enumerate().rev() {
                    let lane = plan.lane(i);
                    prefix[i] =
                        gradient[lane].to_opmath() * (prefix[i] * accumulator[lane]).conjugate();
                    accumulator[lane] = accumulator[lane] * value.to_opmath();
                }
                prefix.into_iter().map(T::from_opmath).collect()
            } else {
                input
                    .iter()
                    .enumerate()
                    .map(|(i, &value)| {
                        let lane = plan.lane(i);
                        let derivative = (saved[lane].to_opmath() / value.to_opmath()).conjugate();
                        T::from_opmath(gradient[lane].to_opmath() * derivative)
                    })
                    .collect()
            }
        })
        .saving_versions(&[source]);
        Self::operation_saving_output(output, shape, edge)
    }

    pub(super) fn logsumexp_reduce(
        &self,
        plan: ReductionPlan,
        exp: fn(T::OpMath) -> T::OpMath,
        ln: fn(T::OpMath) -> T::OpMath,
    ) -> Self {
        let input = self.data();
        let mut maximum = vec![f64::NEG_INFINITY; plan.len];
        for (i, &value) in input.iter().enumerate() {
            let lane = plan.lane(i);
            let real = match value.to_scalar() {
                ScalarValue::Complex { re, .. } => re,
                ScalarValue::Float(value) => value,
                _ => unreachable!("logsumexp operates on differentiable dtypes"),
            };
            if real > maximum[lane] || real.is_nan() {
                maximum[lane] = real;
            }
        }
        let shifts: Vec<_> = maximum
            .into_iter()
            .map(|value| T::OpMath::from_f64(if value.is_infinite() { 0.0 } else { value }))
            .collect();
        let mut sums = vec![T::OpMath::ZERO; plan.len];
        for (i, &value) in input.iter().enumerate() {
            let lane = plan.lane(i);
            sums[lane] += exp(value.to_opmath() - shifts[lane]);
        }
        let output: Rc<[T]> = sums
            .into_iter()
            .zip(shifts)
            .map(|(sum, shift)| T::from_opmath(ln(sum) + shift))
            .collect();
        let saved = output.clone();
        let shape = plan.shape.clone();
        let edge = Edge::new(self, move |gradient| {
            input
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    let lane = plan.lane(i);
                    let derivative = exp(value.to_opmath() - saved[lane].to_opmath()).conjugate();
                    T::from_opmath(gradient[lane].to_opmath() * derivative)
                })
                .collect()
        })
        .saving(&[self]);
        Self::operation_saving_output(output, shape, edge)
    }
}

pub(super) fn float_logsumexp<T: crate::FloatElement>(
    input: &CpuTensor<T>,
    plan: ReductionPlan,
) -> CpuTensor<T> {
    input.logsumexp_reduce(plan, FloatMath::exp, FloatMath::ln)
}

pub(super) fn validate_arithmetic(
    op: Arithmetic,
    input_dtype: DType,
    output_dtype: DType,
    is_meta: bool,
) -> Result<()> {
    if matches!(op, Arithmetic::Mean | Arithmetic::NanMean) && !output_dtype.is_differentiable() {
        return Err(Error::InvalidArgument(
            "mean requires a floating-point or complex output dtype",
        ));
    }
    if op == Arithmetic::NanMean && !input_dtype.is_differentiable() {
        return Err(Error::InvalidArgument(
            "nanmean requires a floating-point or complex input dtype",
        ));
    }
    if !is_meta
        && op.ignores_nan()
        && (input_dtype.is_complex()
            || (input_dtype.is_floating_point() && !output_dtype.is_floating_point()))
    {
        return Err(Error::InvalidArgument(
            "CPU NaN reductions require real floating-point inputs and outputs, or integral inputs",
        ));
    }
    if !is_meta && output_dtype == DType::C32 {
        return Err(Error::InvalidArgument(
            "CPU complex32 arithmetic reductions are unsupported",
        ));
    }
    Ok(())
}
