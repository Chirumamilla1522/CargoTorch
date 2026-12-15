use super::{
    layout::{dense_strides, Layout},
    CpuTensor, Edge,
};
use crate::{
    numel, Error, FloatElement, FloatMath, NumericElement, NumericMath, Result, TensorElement,
};

impl<T: TensorElement> CpuTensor<T> {
    /// Returns a storage-sharing view with axes permuted in the given order.
    pub fn permute(&self, dims: &[isize]) -> Result<Self> {
        let axes = permutation(dims, self.shape().len())?;
        let shape: Vec<_> = axes.iter().map(|&axis| self.shape()[axis]).collect();
        let strides = axes.iter().map(|&axis| self.strides()[axis]).collect();
        let dense = dense_strides(self.shape());
        let logical = axes.iter().map(|&axis| dense[axis]).collect();
        let layout = Layout::strided(shape, strides, self.storage_offset(), self.numel());
        Ok(self.reindex_view(layout, logical, 0))
    }

    pub fn transpose(&self, first: isize, second: isize) -> Result<Self> {
        let axes = transpose_axes(first, second, self.shape().len())?;
        self.permute(&axes)
    }
}

impl<T: NumericElement> CpuTensor<T> {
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
        let mut output = vec![T::OpMath::ZERO; count];
        let factor = if mean {
            T::OpMath::ONE / T::OpMath::from_f64(width as f64)
        } else {
            T::OpMath::ONE
        };
        let inner = if self.numel() == 0 {
            1
        } else {
            numel(&self.shape()[axis + 1..])?
        };
        if self.numel() != 0 {
            for (out, block) in output
                .chunks_exact_mut(inner)
                .zip(self.data().chunks_exact(width * inner))
            {
                for row in block.chunks_exact(inner) {
                    for (sum, &value) in out.iter_mut().zip(row) {
                        *sum += value.to_opmath();
                    }
                }
            }
        }
        if mean {
            for value in &mut output {
                *value /= T::OpMath::from_f64(width as f64);
            }
        }
        let size = self.numel();
        let edge = Edge::new(self, move |gradient| {
            let mut result = Vec::with_capacity(size);
            if size != 0 {
                for block in gradient.chunks_exact(inner) {
                    for _ in 0..width {
                        result.extend(
                            block
                                .iter()
                                .map(|&value| T::from_opmath(value.to_opmath() * factor)),
                        );
                    }
                }
            }
            result
        });
        Ok(Self::operation(
            output.into_iter().map(T::from_opmath).collect(),
            shape,
            vec![edge],
        ))
    }
}

impl<T: FloatElement> CpuTensor<T> {
    pub fn softmax(&self, dim: isize) -> Result<Self> {
        self.normalized_exponential(dim, false)
    }

    pub fn log_softmax(&self, dim: isize) -> Result<Self> {
        self.normalized_exponential(dim, true)
    }

    fn normalized_exponential(&self, dim: isize, logarithm: bool) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        let size = self.numel();
        let mut values = vec![T::ZERO; size];
        let width = self.shape().get(axis).copied().unwrap_or(1);
        let last_axis = axis + 1 >= self.shape().len();
        let inner = if self.shape().is_empty() || size == 0 {
            1
        } else {
            numel(&self.shape()[axis + 1..])?
        };
        let input: &[T] = &self.data();
        visit_lanes(size, width, inner, |lane| {
            let max = lane
                .clone()
                .map(|index| input[index].to_opmath())
                .fold(T::OpMath::NEG_INFINITY, T::OpMath::max);
            let total: T::OpMath = lane
                .clone()
                .map(|index| (input[index].to_opmath() - max).exp())
                .sum();
            let log_total = if logarithm && last_axis {
                // ATen's last-axis CPU kernel stores both of these intermediates
                // in the output dtype before subtracting.
                T::from_opmath(total).ln().to_opmath()
            } else {
                total.ln()
            };
            for index in lane {
                let shifted = input[index].to_opmath() - max;
                values[index] = T::from_opmath(if logarithm {
                    shifted - log_total
                } else {
                    shifted.exp() / total
                });
            }
        });

        let values: std::rc::Rc<[T]> = values.into();
        let normalized = values.clone();
        let edge = Edge::new(self, move |gradient| {
            let mut result = vec![T::ZERO; size];
            visit_lanes(size, width, inner, |lane| {
                let total: T::OpMath = if logarithm {
                    lane.clone().map(|index| gradient[index].to_opmath()).sum()
                } else {
                    lane.clone()
                        .map(|index| gradient[index].to_opmath() * normalized[index].to_opmath())
                        .sum()
                };
                for index in lane {
                    let grad = gradient[index].to_opmath();
                    let value = normalized[index].to_opmath();
                    result[index] = T::from_opmath(if logarithm {
                        grad - value.exp() * total
                    } else {
                        value * (grad - total)
                    });
                }
            });
            result
        });
        Ok(Self::operation_saving_output(
            values,
            self.shape().to_vec(),
            edge,
        ))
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

/// Logical row-major lanes along a tensor axis, independent of storage strides.
#[derive(Clone, Copy)]
pub(super) struct AxisLanes {
    pub axis: usize,
    pub width: usize,
    pub len: usize,
    inner: usize,
}

impl AxisLanes {
    pub fn new(shape: &[usize], dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, shape.len().max(1))?;
        let len = numel(shape)?;
        let width = shape.get(axis).copied().unwrap_or(1);
        let inner = if shape.is_empty() || len == 0 {
            1
        } else {
            numel(&shape[axis + 1..])?
        };
        Ok(Self {
            axis,
            width,
            len,
            inner,
        })
    }

    pub fn lanes(self) -> std::ops::Range<usize> {
        0..self.len.checked_div(self.width).unwrap_or(0)
    }

    pub fn positions(
        self,
        lane: usize,
        width: usize,
    ) -> impl DoubleEndedIterator<Item = usize> + ExactSizeIterator + Clone {
        let start = (lane / self.inner) * (width * self.inner) + lane % self.inner;
        (0..width).map(move |index| start + index * self.inner)
    }
}

pub(super) fn permutation(dims: &[isize], rank: usize) -> Result<Vec<usize>> {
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
    Ok(axes)
}

pub(super) fn transpose_axes(first: isize, second: isize, rank: usize) -> Result<Vec<isize>> {
    let first = normalize_axis(first, rank.max(1))?;
    let second = normalize_axis(second, rank.max(1))?;
    let mut axes: Vec<_> = (0..rank as isize).collect();
    if first != second {
        axes.swap(first, second);
    }
    Ok(axes)
}

pub(super) fn axis_mask(dims: &[isize], rank: usize) -> Result<Vec<bool>> {
    let mut selected = vec![false; rank.max(1)];
    for &dim in dims {
        let axis = normalize_axis(dim, selected.len())?;
        if std::mem::replace(&mut selected[axis], true) {
            return Err(Error::InvalidArgument("dimensions must be unique"));
        }
    }
    Ok(selected)
}

pub(super) fn movedim_axes(
    source: &[isize],
    destination: &[isize],
    rank: usize,
) -> Result<Vec<isize>> {
    if source.len() != destination.len() {
        return Err(Error::InvalidArgument(
            "movedim source and destination must have the same length",
        ));
    }
    let used = axis_mask(source, rank)?;
    axis_mask(destination, rank)?;
    if rank == 0 {
        return Ok(Vec::new());
    }
    let mut order = vec![None; rank];
    for (&source, &destination) in source.iter().zip(destination) {
        order[normalize_axis(destination, rank)?] = Some(normalize_axis(source, rank)? as isize);
    }
    let mut remaining = (0..rank).filter(|&axis| !used[axis]);
    Ok(order
        .into_iter()
        .map(|axis| {
            axis.unwrap_or_else(|| remaining.next().expect("unplaced source axis") as isize)
        })
        .collect())
}

pub(super) fn normalize_axis(dim: isize, rank: usize) -> Result<usize> {
    let axis = if dim < 0 { dim + rank as isize } else { dim };
    if (0..rank as isize).contains(&axis) {
        Ok(axis as usize)
    } else {
        Err(Error::InvalidArgument("dimension index is out of range"))
    }
}
