use super::{
    layout::{dense_strides, Layout},
    Edge, Tensor,
};
use crate::{numel, Error, Result};

impl Tensor {
    /// Returns a storage-sharing view with axes permuted in the given order.
    pub fn permute(&self, dims: &[isize]) -> Result<Self> {
        let rank = self.shape().len();
        if dims.len() != rank {
            return Err(Error::InvalidArgument(
                "permute expects one axis for every dimension",
            ));
        }
        let mut seen = vec![false; rank];
        let mut axes = Vec::with_capacity(rank);
        for &dim in dims {
            let axis = normalize_axis(dim, rank)?;
            if std::mem::replace(&mut seen[axis], true) {
                return Err(Error::InvalidArgument("permute axes must be unique"));
            }
            axes.push(axis);
        }
        let shape: Vec<_> = axes.iter().map(|&axis| self.shape()[axis]).collect();
        let strides = axes.iter().map(|&axis| self.strides()[axis]).collect();
        let dense = dense_strides(self.shape());
        let logical = axes.iter().map(|&axis| dense[axis]).collect();
        let layout = Layout::strided(shape, strides, self.storage_offset(), self.numel());
        Ok(self.reindex_view(layout, logical, 0))
    }

    pub fn transpose(&self, first: isize, second: isize) -> Result<Self> {
        let rank = self.shape().len();
        let first = normalize_axis(first, rank.max(1))?;
        let second = normalize_axis(second, rank.max(1))?;
        let mut axes: Vec<_> = (0..rank as isize).collect();
        if first != second {
            axes.swap(first, second);
        }
        self.permute(&axes)
    }

    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, false)
    }

    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.reduce_dim(dim, keepdim, true)
    }

    fn reduce_dim(&self, dim: isize, keepdim: bool, mean: bool) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        if self.shape().is_empty() {
            return self.reshape(&[]);
        }
        let width = self.shape()[axis];
        let mut shape = self.shape().to_vec();
        if keepdim {
            shape[axis] = 1;
        } else {
            shape.remove(axis);
        }
        let count = numel(&shape)?;
        let mut output = vec![0.0; count];
        let factor = if mean { 1.0 / width as f32 } else { 1.0 };
        let inner = if self.data().is_empty() {
            1
        } else {
            numel(&self.shape()[axis + 1..])?
        };
        if !self.data().is_empty() {
            for (out, block) in output
                .chunks_exact_mut(inner)
                .zip(self.data().chunks_exact(width * inner))
            {
                for row in block.chunks_exact(inner) {
                    for (sum, &value) in out.iter_mut().zip(row) {
                        *sum += value;
                    }
                }
            }
        }
        if mean {
            for value in &mut output {
                *value /= width as f32;
            }
        }
        let size = self.data().len();
        let edge = Edge::new(self, move |gradient| {
            let mut result = Vec::with_capacity(size);
            if size != 0 {
                for block in gradient.chunks_exact(inner) {
                    for _ in 0..width {
                        result.extend(block.iter().map(|&value| value * factor));
                    }
                }
            }
            result
        });
        Ok(Self::operation(output.into(), shape, vec![edge]))
    }

    pub fn softmax(&self, dim: isize) -> Result<Self> {
        self.normalized_exponential(dim, false)
    }

    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        self.normalized_exponential(dim, true)
    }

    fn normalized_exponential(&self, dim: isize, logarithm: bool) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        let size = self.data().len();
        let mut values = vec![0.0; size];
        let width = self.shape().get(axis).copied().unwrap_or(1);
        let inner = if self.shape().is_empty() || size == 0 {
            1
        } else {
            numel(&self.shape()[axis + 1..])?
        };
        visit_lanes(size, width, inner, |lane| {
            let max = lane
                .clone()
                .map(|index| self.data()[index])
                .fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = lane
                .clone()
                .map(|index| (self.data()[index] - max).exp())
                .sum();
            let log_total = total.ln();
            for index in lane {
                let shifted = self.data()[index] - max;
                values[index] = if logarithm {
                    shifted - log_total
                } else {
                    shifted.exp() / total
                };
            }
        });

        let values: std::rc::Rc<[f32]> = values.into();
        let normalized = values.clone();
        let edge = Edge::new(self, move |gradient| {
            let mut result = vec![0.0; size];
            visit_lanes(size, width, inner, |lane| {
                let total: f32 = if logarithm {
                    lane.clone().map(|index| gradient[index]).sum()
                } else {
                    lane.clone()
                        .map(|index| gradient[index] * normalized[index])
                        .sum()
                };
                for index in lane {
                    result[index] = if logarithm {
                        gradient[index] - normalized[index].exp() * total
                    } else {
                        normalized[index] * (gradient[index] - total)
                    };
                }
            });
            result
        });
        Ok(Self::operation(values, self.shape().to_vec(), vec![edge]))
    }
}

fn visit_lanes(
    size: usize,
    width: usize,
    inner: usize,
    mut visit: impl FnMut(std::iter::StepBy<std::ops::Range<usize>>),
) {
    if size != 0 {
        let block_size = width * inner;
        for start in (0..size).step_by(block_size) {
            for lane in 0..inner {
                visit((start + lane..start + block_size).step_by(inner));
            }
        }
    }
}

pub(super) fn normalize_axis(dim: isize, rank: usize) -> Result<usize> {
    let axis = if dim < 0 { dim + rank as isize } else { dim };
    if (0..rank as isize).contains(&axis) {
        Ok(axis as usize)
    } else {
        Err(Error::InvalidArgument("dimension index is out of range"))
    }
}
