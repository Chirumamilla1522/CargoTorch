use crate::{numel, Error, Result, TensorElement};

use super::{
    axis::{axis_mask, normalize_axis},
    layout::{dense_strides, offset_for, Layout},
    CpuTensor,
};

pub(super) struct Diagonal {
    pub layout: Layout,
    first: usize,
    second: usize,
    offset_axis: usize,
    start: usize,
    width: usize,
}

impl Layout {
    pub fn slice_range(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<(usize, usize, usize)> {
        let axis = normalize_axis(dim, self.shape.len())?;
        if step == 0 {
            return Err(Error::InvalidArgument("slice step must be positive"));
        }
        let width = self.shape[axis];
        let start = start.map_or(0, |bound| slice_bound(bound, width));
        let end = end.map_or(width, |bound| slice_bound(bound, width));
        Ok((axis, start, end))
    }

    pub fn narrow_range(
        &self,
        dim: isize,
        start: isize,
        length: usize,
    ) -> Result<(usize, usize, usize)> {
        let axis = normalize_axis(dim, self.shape.len())?;
        let width = self.shape[axis];
        let (start, end) = relative_index(start, width)
            .and_then(|start| start.checked_add(length).map(|end| (start, end)))
            .filter(|&(_, end)| end <= width)
            .ok_or(Error::InvalidArgument("narrow range is out of bounds"))?;
        Ok((axis, start, end))
    }

    pub fn slice_axis(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let mut shape = self.shape.clone();
        shape[axis] = end.saturating_sub(start).div_ceil(step);
        let len = numel(&shape)?;
        let mut strides = self.strides.clone();
        let offset = offset_for(self.offset, start, strides[axis])?;
        strides[axis] = strides[axis]
            .checked_mul(step)
            .ok_or(Error::ShapeOverflow)?;
        Ok(Self::strided(shape, strides, offset, len))
    }

    pub fn select_index(&self, dim: isize, index: isize) -> Result<(usize, usize)> {
        let axis = normalize_axis(dim, self.shape.len())?;
        let width = self.shape[axis];
        let index = relative_index(index, width)
            .filter(|&index| index < width)
            .ok_or(Error::InvalidArgument("select index is out of range"))?;
        Ok((axis, index))
    }

    pub fn select_axis(&self, axis: usize, index: usize) -> Result<Self> {
        let mut shape = self.shape.clone();
        shape.remove(axis);
        let len = numel(&shape)?;
        let mut strides = self.strides.clone();
        let offset = offset_for(self.offset, index, strides.remove(axis))?;
        Ok(Self::strided(shape, strides, offset, len))
    }

    pub fn unsqueezed(&self, dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape.len() + 1)?;
        let stride = if axis == self.shape.len() {
            1
        } else {
            self.shape[axis]
                .checked_mul(self.strides[axis])
                .ok_or(Error::ShapeOverflow)?
        };
        let mut shape = self.shape.clone();
        shape.insert(axis, 1);
        let mut strides = self.strides.clone();
        strides.insert(axis, stride);
        Ok(Self::strided(shape, strides, self.offset, self.len))
    }

    pub fn squeezed(&self, selected: impl Fn(usize) -> bool) -> Self {
        let (shape, strides) = self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .enumerate()
            .filter_map(|(axis, (size, stride))| {
                (size != 1 || !selected(axis)).then_some((size, stride))
            })
            .unzip();
        Self::strided(shape, strides, self.offset, self.len)
    }

    pub fn flattened_shape(&self, start_dim: isize, end_dim: isize) -> Result<Option<Vec<usize>>> {
        let rank = self.shape.len().max(1);
        let start = normalize_axis(start_dim, rank)?;
        let end = normalize_axis(end_dim, rank)?;
        if start > end {
            return Err(Error::InvalidArgument(
                "flatten dimensions must be in order",
            ));
        }
        if self.shape.is_empty() {
            return Ok(Some(vec![1]));
        }
        if start == end {
            return Ok(None);
        }
        let mut shape = self.shape[..start].to_vec();
        shape.push(numel(&self.shape[start..=end])?);
        shape.extend_from_slice(&self.shape[end + 1..]);
        Ok(Some(shape))
    }

    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Diagonal> {
        let rank = self.shape.len();
        let first = normalize_axis(dim1, rank)?;
        let second = normalize_axis(dim2, rank)?;
        if first == second {
            return Err(Error::InvalidArgument(
                "diagonal dimensions must be distinct",
            ));
        }
        let offset_axis = if offset < 0 { first } else { second };
        let start = offset.unsigned_abs();
        let mut sizes = [self.shape[first], self.shape[second]];
        sizes[usize::from(offset >= 0)] = self.shape[offset_axis].saturating_sub(start);
        let width = sizes[0].min(sizes[1]);
        let (mut shape, mut strides): (Vec<_>, Vec<_>) = self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .enumerate()
            .filter_map(|(axis, sizes)| (axis != first && axis != second).then_some(sizes))
            .unzip();
        shape.push(width);
        let len = numel(&shape)?;
        let storage_offset = if width == 0 {
            self.offset
        } else {
            offset_for(self.offset, start, self.strides[offset_axis])?
        };
        strides.push(
            self.strides[first]
                .checked_add(self.strides[second])
                .ok_or(Error::ShapeOverflow)?,
        );
        let layout = Self::strided(shape, strides, storage_offset, len);
        Ok(Diagonal {
            layout,
            first,
            second,
            offset_axis,
            start,
            width,
        })
    }

    pub fn unfolded(&self, dim: isize, size: usize, step: usize) -> Result<(Self, usize)> {
        let axis = normalize_axis(dim, self.shape.len().max(1))?;
        let width = self.shape.get(axis).copied().unwrap_or(1);
        if size > width || step == 0 {
            return Err(Error::InvalidArgument(
                "unfold requires a positive step and a window no larger than the dimension",
            ));
        }
        let mut shape = self.shape.clone();
        let mut strides = self.strides.clone();
        if shape.is_empty() {
            strides.push(1);
        } else {
            shape[axis] = ((width - size) / step)
                .checked_add(1)
                .ok_or(Error::ShapeOverflow)?;
            strides.push(strides[axis]);
            strides[axis] = strides[axis]
                .checked_mul(step)
                .ok_or(Error::ShapeOverflow)?;
        }
        shape.push(size);
        let len = numel(&shape)?;
        Ok((Self::strided(shape, strides, self.offset, len), axis))
    }
}

impl<T: TensorElement> CpuTensor<T> {
    /// Slices an axis with Python-style bounds and a positive step.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        let (axis, start, end) = self.0.layout.slice_range(dim, start, end, step)?;
        self.slice_axis(axis, start, end, step)
    }

    /// Returns a fixed-length range along the given axis.
    pub fn narrow(&self, dim: isize, start: isize, length: usize) -> Result<Self> {
        let (axis, start, end) = self.0.layout.narrow_range(dim, start, length)?;
        self.slice_axis(axis, start, end, 1)
    }

    pub(super) fn slice_axis(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<Self> {
        let layout = self.0.layout.slice_axis(axis, start, end, step)?;
        let mut logical = dense_strides(self.shape());
        let logical_offset = if layout.len == 0 {
            0
        } else {
            start * logical[axis]
        };
        // Singleton dimensions never advance the logical address.
        logical[axis] = if layout.shape[axis] > 1 && layout.len != 0 {
            logical[axis] * step
        } else {
            0
        };
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Selects one index of an axis and removes that axis from the result.
    pub fn select(&self, dim: isize, index: isize) -> Result<Self> {
        let (axis, index) = self.0.layout.select_index(dim, index)?;
        self.select_axis(axis, index)
    }

    pub(super) fn select_axis(&self, axis: usize, index: usize) -> Result<Self> {
        let layout = self.0.layout.select_axis(axis, index)?;
        let mut logical = dense_strides(self.shape());
        let logical_stride = logical.remove(axis);
        let logical_offset = if layout.len == 0 {
            0
        } else {
            index * logical_stride
        };
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Inserts a size-one axis. A negative index counts from the resulting rank.
    pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
        let layout = self.0.layout.unsqueezed(dim)?;
        Ok(self.storage_view(layout, |gradient| gradient.to_vec()))
    }

    /// Removes all size-one axes.
    pub fn squeeze(&self) -> Self {
        self.squeeze_axes(|_| true)
    }

    /// Removes the given axis when its size is one.
    pub fn squeeze_dim(&self, dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        Ok(self.squeeze_axes(|i| i == axis))
    }

    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let selected = axis_mask(dims, self.shape().len())?;
        Ok(self.squeeze_axes(|i| selected[i]))
    }

    /// Returns a view with the same shape and strides.
    pub fn alias(&self) -> Self {
        self.storage_view(self.0.layout.clone(), |gradient| gradient.to_vec())
    }

    fn squeeze_axes(&self, selected: impl Fn(usize) -> bool) -> Self {
        let layout = self.0.layout.squeezed(selected);
        self.storage_view(layout, |gradient| gradient.to_vec())
    }

    /// Combines an inclusive range of dimensions using reshape semantics.
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self> {
        match self.0.layout.flattened_shape(start_dim, end_dim)? {
            Some(shape) => self.reshape_layout(shape, false),
            None => Ok(self.clone()),
        }
    }

    /// Appends a diagonal along the two specified axes as the last dimension.
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        let Diagonal {
            layout,
            first,
            second,
            offset_axis,
            start,
            width,
        } = self.0.layout.diagonal(offset, dim1, dim2)?;
        let dense = dense_strides(self.shape());
        let mut logical: Vec<_> = dense
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(axis, stride)| (axis != first && axis != second).then_some(stride))
            .collect();
        logical.push(if layout.len != 0 && width > 1 {
            dense[first] + dense[second]
        } else {
            0
        });
        let logical_offset = if layout.len == 0 {
            0
        } else {
            start * dense[offset_axis]
        };
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Returns sliding windows along an axis and appends the window size as the last dimension.
    pub fn unfold(&self, dim: isize, size: usize, step: usize) -> Result<Self> {
        let (layout, axis) = self.0.layout.unfolded(dim, size, step)?;
        let mut logical = dense_strides(self.shape());
        if logical.is_empty() {
            logical.push(1);
        } else {
            logical.push(logical[axis]);
            logical[axis] = if layout.len != 0 && layout.shape[axis] > 1 {
                logical[axis] * step
            } else {
                0
            };
        }
        Ok(self.reindex_view(layout, logical, 0))
    }
}

fn relative_index(index: isize, width: usize) -> Option<usize> {
    if index < 0 {
        width.checked_sub(index.unsigned_abs())
    } else {
        Some(index as usize)
    }
}

pub(super) fn slice_bound(bound: isize, width: usize) -> usize {
    if bound < 0 {
        width.saturating_sub(bound.unsigned_abs())
    } else {
        (bound as usize).min(width)
    }
}
