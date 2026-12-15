use std::rc::Rc;

use crate::{is_grad_enabled, Complex32, Complex64, Result, TensorElement};

use super::{CpuTensor, Edge, SavedVersion, TensorData};

/// Reduction applied to values written to the same destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexedReduction {
    Sum,
    Product,
    Mean,
    Min,
    Max,
}

#[derive(Clone, Copy)]
pub(super) struct Reducer {
    pub operation: IndexedReduction,
    pub include_self: bool,
    /// The CPU slice kernel stores a rounded result after each source slice.
    pub round_each_write: bool,
}

pub(super) struct ReductionPositions {
    pub source: Vec<usize>,
    pub destination: Vec<usize>,
}

impl ReductionPositions {
    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.source
            .iter()
            .copied()
            .zip(self.destination.iter().copied())
    }
}

pub(super) enum SourceGradient {
    Selected,
    Broadcast(Vec<(usize, usize)>),
    Unsupported(&'static str),
}

pub(super) struct ReductionBackward {
    pub input_error: Option<&'static str>,
    pub source: SourceGradient,
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn reduce_indexed(
        &self,
        source: &Self,
        reducer: Reducer,
        positions: ReductionPositions,
        backward: ReductionBackward,
        saved: [SavedVersion; 3],
    ) -> Self
    where
        T::OpMath: ReductionMath,
    {
        let (input, source_data) = (self.data(), source.data());
        let touched = touched_positions(input.len(), &positions.destination);
        let (values, counts) = reducer.forward(&input, &source_data, &positions, &touched);
        if !is_grad_enabled() || !(self.requires_grad() || source.requires_grad()) {
            return Self::operation(values.into(), self.shape().to_vec(), Vec::new());
        }
        let values: Rc<[T]> = values.into();
        let pullback = Rc::new(Pullback::new(
            reducer,
            input,
            source_data,
            values.clone(),
            &positions,
            touched,
            counts,
        ));
        let input_edge = if let Some(message) = backward.input_error {
            Edge::unsupported(self, message)
        } else {
            let pullback = pullback.clone();
            Edge::new(self, move |gradient| pullback.input(gradient))
        };
        let source_edge = match backward.source {
            SourceGradient::Unsupported(message) => Edge::unsupported(source, message),
            SourceGradient::Selected => {
                let pullback = pullback.clone();
                Edge::new(source, move |gradient| {
                    pullback.source(gradient, positions.pairs())
                })
            }
            SourceGradient::Broadcast(pairs) => Edge::new(source, move |gradient| {
                pullback.source(gradient, pairs.iter().copied())
            }),
        };
        let saved = saved.each_ref();
        Self::operation_saving_output_edges(
            values,
            self.shape().to_vec(),
            vec![
                input_edge.saving_versions(&saved),
                source_edge.saving_versions(&saved),
            ],
        )
    }

    pub(super) fn reduce_indexed_(
        &self,
        source: &Self,
        reducer: Reducer,
        positions: ReductionPositions,
    ) -> Result<()>
    where
        T::OpMath: ReductionMath,
    {
        self.check_grad_for_write(source.requires_grad())?;
        self.check_write_layout()?;
        let input = self.data();
        let touched = touched_positions(input.len(), &positions.destination);
        let (values, _) = reducer.forward(&input, &source.data(), &positions, &touched);
        self.update_values(|_, position| values[position])
    }
}

fn touched_positions(len: usize, destinations: &[usize]) -> Vec<bool> {
    let mut touched = vec![false; len];
    for &position in destinations {
        touched[position] = true;
    }
    touched
}

impl Reducer {
    fn forward<T: TensorElement<OpMath: ReductionMath>>(
        self,
        input: &[T],
        source: &[T],
        positions: &ReductionPositions,
        touched: &[bool],
    ) -> (Vec<T>, Option<Vec<T>>) {
        let mut values = self.fold(input.iter().copied(), |i| source[i], positions, touched);
        let counts = (self.operation == IndexedReduction::Mean).then(|| {
            let mut counts = self.count::<T>(
                std::iter::repeat_n(self.include_self, input.len()),
                positions,
                |_, _| true,
            );
            for (value, count) in values.iter_mut().zip(&mut counts) {
                if *count == T::ZERO {
                    *count = T::ONE;
                }
                *value = div(*value, *count);
            }
            counts
        });
        (values, counts)
    }

    fn fold<T: TensorElement<OpMath: ReductionMath>>(
        self,
        input: impl Iterator<Item = T>,
        source: impl Fn(usize) -> T,
        positions: &ReductionPositions,
        touched: &[bool],
    ) -> Vec<T> {
        use IndexedReduction::{Max, Mean, Min, Product, Sum};
        if positions.source.is_empty() {
            return input.collect();
        }
        let identity = match self.operation {
            Sum | Mean => T::OpMath::ZERO,
            Product => T::OpMath::ONE,
            Min => T::OpMath::extreme_identity(false),
            Max => T::OpMath::extreme_identity(true),
        };
        let mut output: Vec<_> = input
            .zip(touched)
            .map(|(value, &hit)| {
                if !self.include_self && hit {
                    identity
                } else {
                    value.to_opmath()
                }
            })
            .collect();
        for (from, to) in positions.pairs() {
            let value = source(from).to_opmath();
            let next = match self.operation {
                Sum | Mean => output[to].accumulate(value),
                Product => output[to].multiply(value),
                Min => output[to].extreme(value, false),
                Max => output[to].extreme(value, true),
            };
            output[to] = self.round::<T>(next);
        }
        output.into_iter().map(T::from_opmath).collect()
    }

    fn count<T: TensorElement<OpMath: ReductionMath>>(
        self,
        input: impl Iterator<Item = bool>,
        positions: &ReductionPositions,
        selected: impl Fn(usize, usize) -> bool,
    ) -> Vec<T> {
        let mut counts: Vec<_> = input
            .map(|value| {
                if value {
                    T::OpMath::ONE
                } else {
                    T::OpMath::ZERO
                }
            })
            .collect();
        for (from, to) in positions.pairs() {
            if selected(from, to) {
                counts[to] = self.round::<T>(counts[to].accumulate(T::OpMath::ONE));
            }
        }
        counts.into_iter().map(T::from_opmath).collect()
    }

    fn round<T: TensorElement>(self, value: T::OpMath) -> T::OpMath {
        if self.round_each_write {
            T::from_opmath(value).to_opmath()
        } else {
            value
        }
    }
}

enum GradientRule<T> {
    Sum,
    Mean(Vec<T>),
    Extreme(Vec<T>),
    Product {
        no_input_zero: Vec<T>,
        no_source_single_zero: Vec<T>,
        one_source_zero: Vec<bool>,
    },
}

struct Pullback<T> {
    rule: GradientRule<T>,
    input: TensorData<T>,
    source: TensorData<T>,
    output: Rc<[T]>,
    touched: Vec<bool>,
    include_self: bool,
}

impl<T: TensorElement<OpMath: ReductionMath>> Pullback<T> {
    fn new(
        reducer: Reducer,
        input: TensorData<T>,
        source: TensorData<T>,
        output: Rc<[T]>,
        positions: &ReductionPositions,
        touched: Vec<bool>,
        counts: Option<Vec<T>>,
    ) -> Self {
        let rule = match reducer.operation {
            IndexedReduction::Sum => GradientRule::Sum,
            IndexedReduction::Mean => GradientRule::Mean(counts.expect("mean counts")),
            IndexedReduction::Min | IndexedReduction::Max => {
                // ATen counts an original input tied with the result even when its
                // own gradient is zeroed by include_self=false.
                let ties = reducer.count::<T>(
                    input.iter().zip(output.iter()).map(|(a, b)| a == b),
                    positions,
                    |from, to| source[from] == output[to],
                );
                GradientRule::Extreme(ties)
            }
            IndexedReduction::Product => {
                let zero_counts = reducer.count::<T>(
                    std::iter::repeat_n(false, input.len()),
                    positions,
                    |from, _| source[from] == T::ZERO,
                );
                let one_source_zero: Vec<_> = zero_counts
                    .into_iter()
                    .map(|count| count == T::ONE)
                    .collect();
                let mut replace = vec![false; source.len()];
                for (from, to) in positions.pairs() {
                    replace[from] = one_source_zero[to] && source[from] == T::ZERO;
                }
                let no_input_zero = reducer.fold(
                    input.iter().copied().map(nonzero::<T>),
                    |from| source[from],
                    positions,
                    &touched,
                );
                let no_source_single_zero = reducer.fold(
                    input.iter().copied(),
                    |from| if replace[from] { T::ONE } else { source[from] },
                    positions,
                    &touched,
                );
                GradientRule::Product {
                    no_input_zero,
                    no_source_single_zero,
                    one_source_zero,
                }
            }
        };
        Self {
            rule,
            input,
            source,
            output,
            touched,
            include_self: reducer.include_self,
        }
    }

    fn input(&self, gradient: &[T]) -> Vec<T> {
        gradient
            .iter()
            .enumerate()
            .map(|(to, &grad)| {
                if !self.include_self && self.touched[to] {
                    return T::ZERO;
                }
                let value = self.input[to];
                match &self.rule {
                    GradientRule::Sum => grad,
                    GradientRule::Mean(counts) => div(grad, counts[to]),
                    GradientRule::Extreme(counts) => {
                        mul(indicator(value == self.output[to]), div(grad, counts[to]))
                    }
                    GradientRule::Product { no_input_zero, .. } => {
                        div(mul(grad, no_input_zero[to]), nonzero(value))
                    }
                }
            })
            .collect()
    }

    fn source(&self, gradient: &[T], pairs: impl Iterator<Item = (usize, usize)>) -> Vec<T> {
        let mut result = vec![T::ZERO; self.source.len()];
        for (from, to) in pairs {
            let grad = gradient[to];
            let value = self.source[from];
            let contribution = match &self.rule {
                GradientRule::Sum => grad,
                GradientRule::Mean(counts) => div(grad, counts[to]),
                GradientRule::Extreme(counts) => {
                    mul(indicator(value == self.output[to]), div(grad, counts[to]))
                }
                GradientRule::Product {
                    no_source_single_zero,
                    one_source_zero,
                    ..
                } => {
                    if one_source_zero[to] && value == T::ZERO {
                        mul(grad, no_source_single_zero[to])
                    } else {
                        div(mul(grad, self.output[to]), nonzero(value))
                    }
                }
            };
            result[from] = contribution;
        }
        result
    }
}

fn indicator<T: TensorElement>(matches: bool) -> T {
    if matches {
        T::ONE
    } else {
        T::ZERO
    }
}

fn nonzero<T: TensorElement>(value: T) -> T {
    if value == T::ZERO {
        T::ONE
    } else {
        value
    }
}

fn mul<T: TensorElement<OpMath: ReductionMath>>(left: T, right: T) -> T {
    T::from_opmath(left.to_opmath().multiply(right.to_opmath()))
}

fn div<T: TensorElement<OpMath: ReductionMath>>(left: T, right: T) -> T {
    T::from_opmath(left.to_opmath().quotient(right.to_opmath()))
}

pub(super) trait ReductionMath: TensorElement {
    fn multiply(self, right: Self) -> Self;
    fn quotient(self, right: Self) -> Self;
    fn extreme(self, right: Self, max: bool) -> Self;
    fn extreme_identity(max: bool) -> Self;
}

macro_rules! real_reduce_math {
    ($($dtype:ty),+ $(,)?) => {$(
        impl ReductionMath for $dtype {
            fn multiply(self, right: Self) -> Self { self * right }
            fn quotient(self, right: Self) -> Self { self / right }
            fn extreme(self, right: Self, max: bool) -> Self {
                if right.is_nan() || (max && self < right) || (!max && self > right) { right } else { self }
            }
            fn extreme_identity(max: bool) -> Self {
                if max { Self::NEG_INFINITY } else { Self::INFINITY }
            }
        }
    )+};
}
real_reduce_math!(f32, f64);

macro_rules! integral_reduce_math {
    ($($dtype:ty),+ $(,)?) => {$(
        impl ReductionMath for $dtype {
            fn multiply(self, right: Self) -> Self { self.wrapping_mul(right) }
            fn quotient(self, right: Self) -> Self {
                let (a, b) = (i128::from(self), i128::from(right));
                let adjust = (a < 0) != (b < 0) && a % b != 0;
                (a / b - i128::from(adjust)) as Self
            }
            fn extreme(self, right: Self, max: bool) -> Self {
                if max { self.max(right) } else { self.min(right) }
            }
            fn extreme_identity(max: bool) -> Self {
                if max { Self::MIN } else { Self::MAX }
            }
        }
    )+};
}
integral_reduce_math!(u8, i8, i16, i32, i64);

impl ReductionMath for bool {
    fn multiply(self, right: Self) -> Self {
        self && right
    }
    fn quotient(self, _right: Self) -> Self {
        unreachable!("boolean mean is unsupported")
    }
    fn extreme(self, right: Self, max: bool) -> Self {
        if max {
            self || right
        } else {
            self && right
        }
    }
    fn extreme_identity(max: bool) -> Self {
        !max
    }
}

macro_rules! complex_reduce_math {
    ($($dtype:ty),+ $(,)?) => {$(
        impl ReductionMath for $dtype {
            fn multiply(self, right: Self) -> Self { self * right }
            fn quotient(self, right: Self) -> Self { self / right }
            fn extreme(self, _right: Self, _max: bool) -> Self { unreachable!("complex extrema are unsupported") }
            fn extreme_identity(_max: bool) -> Self { unreachable!("complex extrema are unsupported") }
        }
    )+};
}
complex_reduce_math!(Complex32, Complex64);
