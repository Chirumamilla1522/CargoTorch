use std::rc::Rc;

use super::{broadcast_index, broadcast_shape, broadcast_strides, transpose, Edge, Tensor};
use crate::{numel, Error, Result};

impl Tensor {
    /// Multiplies vectors or matrices, broadcasting any leading batch dimensions.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        let (left_batch, rows, inner, left_vector) = match self.shape() {
            &[inner] => (&[][..], 1, inner, true),
            [batch @ .., rows, inner] => (batch, *rows, *inner, false),
            [] => {
                return Err(Error::InvalidArgument(
                    "matmul operands must have rank at least one",
                ))
            }
        };
        let (right_batch, right_inner, columns, right_vector) = match other.shape() {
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
        let size = numel(&shape)?;
        let mut result = vec![0.0; size];

        if size == 0 || inner == 0 {
            let left_len = self.numel();
            let right_len = other.numel();
            return Ok(Self::operation(
                result.into(),
                shape,
                vec![
                    Edge::new(self, move |_| vec![0.0; left_len]),
                    Edge::new(other, move |_| vec![0.0; right_len]),
                ],
            ));
        }

        let batches = numel(&batch)?;
        let layout = Rc::new(BatchProduct {
            rows,
            inner,
            columns,
            output_size: numel(&[rows, columns])?,
            left_size: numel(&[rows, inner])?,
            right_size: numel(&[inner, columns])?,
            left_strides: broadcast_strides(left_batch, batch.len()),
            right_strides: broadcast_strides(right_batch, batch.len()),
            batch,
            batches,
        });

        let left_data = self.data();
        let right_data = other.data();
        for (left, right, output) in layout.offsets() {
            multiply_accumulate(
                &left_data[left..left + layout.left_size],
                &right_data[right..right + layout.right_size],
                &mut result[output..output + layout.output_size],
                inner,
                columns,
            );
        }

        let right = other.clone();
        let left_size = self.numel();
        let left_layout = layout.clone();
        let left_edge = Edge::new(self, move |gradient| {
            let layout = &left_layout;
            let right = right.data();
            let mut result = vec![0.0; left_size];
            for (left_start, right_start, output) in layout.offsets() {
                let right = transpose(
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
        });

        let left = self.clone();
        let right_size = other.numel();
        let right_edge = Edge::new(other, move |gradient| {
            let left = left.data();
            let mut result = vec![0.0; right_size];
            for (left_start, right_start, output) in layout.offsets() {
                let left = transpose(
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
        });

        Ok(Self::operation(
            result.into(),
            shape,
            vec![left_edge, right_edge],
        ))
    }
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

fn multiply_accumulate(
    left: &[f32],
    right: &[f32],
    output: &mut [f32],
    inner: usize,
    columns: usize,
) {
    match columns {
        16 => return multiply_fixed::<16>(left, right, output, inner),
        32 => return multiply_fixed::<32>(left, right, output, inner),
        64 => return multiply_fixed::<64>(left, right, output, inner),
        128 => return multiply_fixed::<128>(left, right, output, inner),
        _ => {}
    }
    for (left_row, output_row) in left
        .chunks_exact(inner)
        .zip(output.chunks_exact_mut(columns))
    {
        for (&factor, right_row) in left_row.iter().zip(right.chunks_exact(columns)) {
            for (value, &right) in output_row.iter_mut().zip(right_row) {
                *value += factor * right;
            }
        }
    }
}

// Constant row widths let the compiler unroll the inner updates.
fn multiply_fixed<const WIDTH: usize>(
    left: &[f32],
    right: &[f32],
    output: &mut [f32],
    inner: usize,
) {
    for (left_row, out) in left.chunks_exact(inner).zip(output.chunks_exact_mut(WIDTH)) {
        let out: &mut [f32; WIDTH] = out.try_into().expect("fixed-width output row");
        for (&factor, row) in left_row.iter().zip(right.chunks_exact(WIDTH)) {
            let row: &[f32; WIDTH] = row.try_into().expect("fixed-width input row");
            for (value, &right) in out.iter_mut().zip(row) {
                *value += factor * right;
            }
        }
    }
}
