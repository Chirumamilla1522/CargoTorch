use std::{
    num::Wrapping,
    ops::{Add, Mul},
    rc::Rc,
};

use super::{
    arithmetic::multiply_scalar, broadcast_index, broadcast_shape, broadcast_strides,
    layout::Layout, transpose, CpuTensor, Edge, SavedVersion,
};
use crate::{
    is_grad_enabled, numel, DType, Error, NumericElement, Result, ScalarValue, TensorElement,
};

pub(super) struct MatmulShape<'a> {
    left_batch: &'a [usize],
    right_batch: &'a [usize],
    rows: usize,
    inner: usize,
    columns: usize,
    batch: Vec<usize>,
    pub shape: Vec<usize>,
}

pub(super) fn matmul_shape<'a>(left: &'a [usize], right: &'a [usize]) -> Result<MatmulShape<'a>> {
    let (left_batch, rows, inner, left_vector) = match left {
        &[inner] => (&[][..], 1, inner, true),
        [batch @ .., rows, inner] => (batch, *rows, *inner, false),
        [] => {
            return Err(Error::InvalidArgument(
                "matmul operands must have rank at least one",
            ))
        }
    };
    let (right_batch, right_inner, columns, right_vector) = match right {
        &[inner] => (&[][..], inner, 1, true),
        [batch @ .., inner, columns] => (batch, *inner, *columns, false),
        [] => {
            return Err(Error::InvalidArgument(
                "matmul operands must have rank at least one",
            ))
        }
    };
    if inner != right_inner {
        return Err(Error::InvalidArgument("matmul inner dimensions must match"));
    }
    let batch = broadcast_shape(left_batch, right_batch)?;
    let mut shape = batch.clone();
    if !left_vector {
        shape.push(rows);
    }
    if !right_vector {
        shape.push(columns);
    }
    Ok(MatmulShape {
        left_batch,
        right_batch,
        rows,
        inner,
        columns,
        batch,
        shape,
    })
}

impl<T: NumericElement> CpuTensor<T> {
    /// Multiplies vectors or matrices, broadcasting any leading batch dimensions.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if T::DTYPE == DType::C32 {
            return Err(Error::InvalidArgument(
                "CPU complex32 matmul is unsupported",
            ));
        }
        let dimensions = matmul_shape(self.shape(), other.shape())?;
        let size = product_size::<T::OpMath>(&dimensions.shape)?;
        let mut result = vec![T::OpMath::ZERO; size];

        if size == 0 || dimensions.inner == 0 {
            let left_len = self.numel();
            let right_len = other.numel();
            return Ok(Self::operation(
                result.into_iter().map(T::from_opmath).collect(),
                dimensions.shape,
                vec![
                    Edge::new(self, move |_| vec![T::ZERO; left_len]).saving(&[other]),
                    Edge::new(other, move |_| vec![T::ZERO; right_len]).saving(&[self]),
                ],
            ));
        }

        let layout = Rc::new(BatchProduct::new(&dimensions)?);

        let left_data: &[T] = &self.data();
        let right_data: &[T] = &other.data();
        for (left, right, output) in layout.offsets() {
            multiply_accumulate(
                &left_data[left..left + layout.left_size],
                &right_data[right..right + layout.right_size],
                &mut result[output..output + layout.output_size],
                layout.inner,
                layout.columns,
            );
        }

        let versions = [
            SavedVersion::new(&self.0.storage),
            SavedVersion::new(&other.0.storage),
        ];
        let edges = layout.edges(self, other, false, ScalarValue::Integer(1), &versions);
        Ok(Self::operation(
            result.into_iter().map(T::from_opmath).collect(),
            dimensions.shape,
            edges,
        ))
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_matmul(&self, other: &Self) -> Result<Self> {
        self.integer_matmul_as(other)
    }

    pub(super) fn integer_matmul_as<U: TensorElement>(&self, other: &Self) -> Result<CpuTensor<U>> {
        let dimensions = matmul_shape(self.shape(), other.shape())?;
        let mut result = vec![Wrapping(0); product_size::<Wrapping<i64>>(&dimensions.shape)?];
        if !result.is_empty() && dimensions.inner != 0 {
            let left_data = self.data();
            let right_data = other.data();
            let plan = BatchProduct::new(&dimensions)?;
            for (left, right, output) in plan.offsets() {
                multiply_integer(
                    &left_data[left..left + plan.left_size],
                    &right_data[right..right + plan.right_size],
                    &mut result[output..output + plan.output_size],
                    plan.inner,
                    plan.columns,
                );
            }
        }
        let values = result
            .into_iter()
            .map(|Wrapping(value)| U::from_scalar(ScalarValue::Integer(value)))
            .collect();
        Ok(CpuTensor::operation(values, dimensions.shape, Vec::new()))
    }
}

fn product_size<T>(shape: &[usize]) -> Result<usize> {
    let len = numel(shape)?;
    len.checked_mul(std::mem::size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(Error::ShapeOverflow)?;
    Ok(len)
}

fn adjoint<T: TensorElement>(values: &[T], rows: usize, columns: usize) -> Vec<T> {
    transpose(values, rows, columns)
        .into_iter()
        .map(T::conjugate)
        .collect()
}

struct BatchProduct {
    rows: usize,
    inner: usize,
    columns: usize,
    output_size: usize,
    left_size: usize,
    right_size: usize,
    batch: Vec<usize>,
    left_strides: Vec<usize>,
    right_strides: Vec<usize>,
    batches: usize,
}

impl BatchProduct {
    fn new(shape: &MatmulShape<'_>) -> Result<Self> {
        let MatmulShape {
            rows,
            inner,
            columns,
            left_batch,
            right_batch,
            batch,
            ..
        } = shape;
        Ok(Self {
            rows: *rows,
            inner: *inner,
            columns: *columns,
            output_size: numel(&[*rows, *columns])?,
            left_size: numel(&[*rows, *inner])?,
            right_size: numel(&[*inner, *columns])?,
            left_strides: broadcast_strides(left_batch, batch.len()),
            right_strides: broadcast_strides(right_batch, batch.len()),
            batch: batch.clone(),
            batches: numel(batch)?,
        })
    }

    fn edges<T: NumericElement>(
        self: &Rc<Self>,
        left: &CpuTensor<T>,
        right: &CpuTensor<T>,
        sum_batches: bool,
        alpha: ScalarValue,
        versions: &[SavedVersion; 2],
    ) -> Vec<Edge<T>> {
        if !is_grad_enabled() || !(left.requires_grad() || right.requires_grad()) {
            return Vec::new();
        }
        let right_input = right.clone();
        let left_size = left.numel();
        let left_layout = self.clone();
        let left_edge = Edge::new(left, move |gradient| {
            let layout = &left_layout;
            let right: &[T] = &right_input.data();
            let mut result = vec![T::OpMath::ZERO; left_size];
            for (left_start, right_start, output) in layout.offsets() {
                let output = if sum_batches { 0 } else { output };
                let right = adjoint(
                    &right[right_start..right_start + layout.right_size],
                    layout.inner,
                    layout.columns,
                );
                multiply_accumulate(
                    &gradient[output..output + layout.output_size],
                    &right,
                    &mut result[left_start..left_start + layout.left_size],
                    layout.columns,
                    layout.inner,
                );
            }
            result
                .into_iter()
                .map(|value| scale_gradient(T::from_opmath(value), alpha))
                .collect()
        })
        .saving_versions(&[&versions[1]]);

        let left_input = left.clone();
        let right_size = right.numel();
        let right_layout = self.clone();
        let right_edge = Edge::new(right, move |gradient| {
            let layout = &right_layout;
            let left: &[T] = &left_input.data();
            let mut result = vec![T::OpMath::ZERO; right_size];
            for (left_start, right_start, output) in layout.offsets() {
                let output = if sum_batches { 0 } else { output };
                let left = adjoint(
                    &left[left_start..left_start + layout.left_size],
                    layout.rows,
                    layout.inner,
                );
                multiply_accumulate(
                    &left,
                    &gradient[output..output + layout.output_size],
                    &mut result[right_start..right_start + layout.right_size],
                    layout.rows,
                    layout.columns,
                );
            }
            result
                .into_iter()
                .map(|value| scale_gradient(T::from_opmath(value), alpha))
                .collect()
        })
        .saving_versions(&[&versions[0]]);

        vec![left_edge, right_edge]
    }

    fn offsets(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        (0..self.batches).map(|index| {
            (
                broadcast_index(index, &self.batch, &self.left_strides) * self.left_size,
                broadcast_index(index, &self.batch, &self.right_strides) * self.right_size,
                index * self.output_size,
            )
        })
    }
}

fn multiply_integer<T: TensorElement>(
    left: &[T],
    right: &[T],
    output: &mut [Wrapping<i64>],
    inner: usize,
    columns: usize,
) {
    for (left_row, output_row) in left
        .chunks_exact(inner)
        .zip(output.chunks_exact_mut(columns))
    {
        for (&factor, right_row) in left_row.iter().zip(right.chunks_exact(columns)) {
            let factor = Wrapping(factor.to_scalar().integer());
            for (value, &right) in output_row.iter_mut().zip(right_row) {
                *value += factor * Wrapping(right.to_scalar().integer());
            }
        }
    }
}

fn multiply_accumulate<T: NumericElement>(
    left: &[T],
    right: &[T],
    output: &mut [T::OpMath],
    inner: usize,
    columns: usize,
) {
    match columns {
        16 => return multiply_fixed::<T, 16>(left, right, output, inner),
        32 => return multiply_fixed::<T, 32>(left, right, output, inner),
        64 => return multiply_fixed::<T, 64>(left, right, output, inner),
        128 => return multiply_fixed::<T, 128>(left, right, output, inner),
        _ => {}
    }
    for (left_row, output_row) in left
        .chunks_exact(inner)
        .zip(output.chunks_exact_mut(columns))
    {
        for (&factor, right_row) in left_row.iter().zip(right.chunks_exact(columns)) {
            let factor = factor.to_opmath();
            for (value, &right) in output_row.iter_mut().zip(right_row) {
                *value += factor * right.to_opmath();
            }
        }
    }
}

// Constant row widths let the compiler unroll the inner updates.
fn multiply_fixed<T: NumericElement, const WIDTH: usize>(
    left: &[T],
    right: &[T],
    output: &mut [T::OpMath],
    inner: usize,
) {
    for (left_row, out) in left.chunks_exact(inner).zip(output.chunks_exact_mut(WIDTH)) {
        let out: &mut [T::OpMath; WIDTH] = out.try_into().expect("fixed-width output row");
        for (&factor, row) in left_row.iter().zip(right.chunks_exact(WIDTH)) {
            let row: &[T; WIDTH] = row.try_into().expect("fixed-width input row");
            let factor = factor.to_opmath();
            for (value, &right) in out.iter_mut().zip(row) {
                *value += factor * right.to_opmath();
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AffineKind {
    Matrix,
    Vector,
    Batched,
    BatchSum,
    Outer,
}

pub(super) struct Affine {
    pub layout: Layout,
    pub kind: AffineKind,
    pub alpha: ScalarValue,
    pub beta: ScalarValue,
    pub backward_errors: [Option<&'static str>; 3],
}

fn scale_gradient<T: NumericElement>(value: T, scale: ScalarValue) -> T {
    match scale.parts_f64() {
        (1.0, 0.0) => value,
        (re, im) if scale.wrapped_dtype().is_complex() => {
            multiply_scalar(value, ScalarValue::Complex { re, im: -im })
        }
        _ => multiply_scalar(value, scale),
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn affine_product(
        &self,
        left: &Self,
        right: &Self,
        options: Affine,
        versions: [SavedVersion; 2],
    ) -> Result<Self> {
        let values = affine_values::<T, NumericProduct>(self, left, right, &options)?;
        let dimensions = matmul_shape(left.shape(), right.shape())?;
        let alpha = options.alpha;
        let beta = options.beta;
        let mut edges = if options.layout.len == 0 || dimensions.inner == 0 {
            let zeros = |input: &Self, version: &SavedVersion| {
                let len = input.numel();
                Edge::new(input, move |_| vec![scale_gradient(T::ZERO, alpha); len])
                    .saving_versions(&[version])
            };
            vec![zeros(left, &versions[1]), zeros(right, &versions[0])]
        } else {
            Rc::new(BatchProduct::new(&dimensions)?).edges(
                left,
                right,
                options.kind == AffineKind::BatchSum,
                alpha,
                &versions,
            )
        };
        for ((edge, input), (message, version)) in edges.iter_mut().zip([left, right]).zip(
            options
                .backward_errors
                .into_iter()
                .zip(versions.iter().rev()),
        ) {
            if let Some(message) = message {
                *edge = Edge::unsupported(input, message).saving_versions(&[version]);
            }
        }
        if self.requires_grad() && is_grad_enabled() {
            edges.push(if let Some(message) = options.backward_errors[2] {
                Edge::unsupported(self, message)
            } else {
                Edge::new(self, move |gradient| {
                    gradient
                        .iter()
                        .map(|&grad| scale_gradient(grad, beta))
                        .collect()
                })
            });
        }
        Ok(Self::operation_with_layout(
            values.into(),
            options.layout,
            edges,
        ))
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn integer_affine_product(
        &self,
        left: &Self,
        right: &Self,
        options: Affine,
    ) -> Result<Self> {
        let values = affine_values::<T, IntegerProduct>(self, left, right, &options)?;
        Ok(Self::operation_with_layout(
            values.into(),
            options.layout,
            Vec::new(),
        ))
    }
}

fn affine_values<T: TensorElement, K: ProductKernel<T>>(
    bias: &CpuTensor<T>,
    left: &CpuTensor<T>,
    right: &CpuTensor<T>,
    options: &Affine,
) -> Result<Vec<T>> {
    let Affine {
        ref layout,
        kind,
        alpha,
        beta,
        ..
    } = *options;
    let len = product_size::<T>(&layout.shape)?;
    let mut values = vec![T::ZERO; len];
    if len == 0 {
        return Ok(values);
    }
    let dimensions = matmul_shape(left.shape(), right.shape())?;
    let narrow = matches!(kind, AffineKind::Outer | AffineKind::Vector);
    let beta = K::coefficient(beta, narrow);
    let alpha = K::coefficient(alpha, narrow);
    let zero = K::Accumulator::default();
    let one = K::load(T::ONE);
    let bias = (beta != zero).then(|| bias.data());
    let bias_term = |i| match &bias {
        Some(bias) if beta == one && kind != AffineKind::Outer => K::load(bias[i]),
        Some(bias) => beta * K::load(bias[i]),
        None => zero,
    };
    let small_batched = kind == AffineKind::Batched
        && dimensions
            .rows
            .saturating_mul(dimensions.columns)
            .saturating_mul(dimensions.inner)
            < 400;
    let evaluate_zero_alpha = matches!(T::DTYPE, DType::F16 | DType::BF16)
        || (kind == AffineKind::Vector && T::DTYPE.is_complex())
        || kind == AffineKind::Outer
        || small_batched;
    if dimensions.inner == 0
        || dimensions.batch.contains(&0)
        || (!evaluate_zero_alpha && alpha == zero)
    {
        for i in 0..len {
            values[layout.position(i)] = K::store(bias_term(i));
        }
        return Ok(values);
    }

    let plan = BatchProduct::new(&dimensions)?;
    product_size::<K::Accumulator>(&[plan.output_size])?;
    let mut product = vec![zero; plan.output_size];
    let left_data = left.data();
    let right_data = right.data();
    for (batch, (l, r, output)) in plan.offsets().enumerate() {
        let left = &left_data[l..l + plan.left_size];
        let right = &right_data[r..r + plan.right_size];
        if kind == AffineKind::Outer {
            for (row, &left) in left.iter().enumerate() {
                let scaled = K::load(K::store(alpha * K::load(left)));
                for (column, &right) in right.iter().enumerate() {
                    product[row * plan.columns + column] =
                        K::load(K::store(scaled * K::load(right)));
                }
            }
        } else {
            product.fill(zero);
            K::multiply(left, right, &mut product, plan.inner, plan.columns);
        }
        for (offset, &dot) in product.iter().enumerate() {
            let index = if kind == AffineKind::BatchSum {
                offset
            } else {
                output + offset
            };
            let position = layout.position(index);
            let product_term = if kind == AffineKind::Outer || alpha == one {
                dot
            } else {
                alpha * dot
            };
            let use_previous = kind == AffineKind::BatchSum && batch != 0;
            values[position] = if use_previous {
                K::store(K::load(values[position]) + product_term)
            } else if bias.is_some() {
                let term = bias_term(index);
                let term = if kind == AffineKind::Outer {
                    K::load(K::store(term))
                } else {
                    term
                };
                K::store(term + product_term)
            } else {
                K::store(product_term)
            };
        }
    }
    Ok(values)
}

trait ProductKernel<T> {
    type Accumulator: Copy
        + Default
        + PartialEq
        + Add<Output = Self::Accumulator>
        + Mul<Output = Self::Accumulator>;

    fn coefficient(value: ScalarValue, narrow: bool) -> Self::Accumulator;
    fn load(value: T) -> Self::Accumulator;
    fn store(value: Self::Accumulator) -> T;
    fn multiply(
        left: &[T],
        right: &[T],
        output: &mut [Self::Accumulator],
        inner: usize,
        columns: usize,
    );
}

struct NumericProduct;

impl<T: NumericElement> ProductKernel<T> for NumericProduct {
    type Accumulator = T::OpMath;

    fn coefficient(value: ScalarValue, narrow: bool) -> Self::Accumulator {
        if narrow {
            T::from_scalar(value).to_opmath()
        } else {
            T::OpMath::from_scalar(value)
        }
    }

    fn load(value: T) -> Self::Accumulator {
        value.to_opmath()
    }

    fn store(value: Self::Accumulator) -> T {
        T::from_opmath(value)
    }

    fn multiply(
        left: &[T],
        right: &[T],
        output: &mut [Self::Accumulator],
        inner: usize,
        columns: usize,
    ) {
        multiply_accumulate(left, right, output, inner, columns)
    }
}

struct IntegerProduct;

impl<T: TensorElement> ProductKernel<T> for IntegerProduct {
    type Accumulator = Wrapping<i64>;

    fn coefficient(value: ScalarValue, _narrow: bool) -> Self::Accumulator {
        Self::load(T::from_scalar(value))
    }

    fn load(value: T) -> Self::Accumulator {
        Wrapping(value.to_scalar().integer())
    }

    fn store(value: Self::Accumulator) -> T {
        T::from_scalar(ScalarValue::Integer(value.0))
    }

    fn multiply(
        left: &[T],
        right: &[T],
        output: &mut [Self::Accumulator],
        inner: usize,
        columns: usize,
    ) {
        multiply_integer(left, right, output, inner, columns)
    }
}
