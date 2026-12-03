use std::collections::HashMap;
use std::rc::Rc;

use crate::{check_length, numel, Error, Result};

use super::{axis::normalize_axis, broadcast_index, Edge, Tensor};

#[derive(Clone)]
pub(super) struct Layout {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
    pub len: usize,
    pub contiguous: bool,
}

impl Layout {
    pub fn dense(shape: Vec<usize>, len: usize) -> Self {
        Self {
            strides: dense_strides(&shape),
            shape,
            offset: 0,
            len,
            contiguous: true,
        }
    }

    pub fn strided(shape: Vec<usize>, strides: Vec<usize>, offset: usize, len: usize) -> Self {
        let mut expected = 1;
        let contiguous = len == 0
            || shape.iter().zip(&strides).rev().all(|(&size, &stride)| {
                if size == 1 {
                    return true;
                }
                let matches = stride == expected;
                expected *= size;
                matches
            });
        Self {
            shape,
            strides,
            offset,
            len,
            contiguous,
        }
    }

    pub fn position(&self, index: usize) -> usize {
        self.offset + broadcast_index(index, &self.shape, &self.strides)
    }
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.0.layout.len
    }

    /// Returns the element stride of each axis.
    pub fn strides(&self) -> &[usize] {
        &self.0.layout.strides
    }

    pub fn stride(&self, dim: isize) -> Result<usize> {
        Ok(self.strides()[normalize_axis(dim, self.shape().len())?])
    }

    pub fn storage_offset(&self) -> usize {
        self.0.layout.offset
    }

    pub fn is_contiguous(&self) -> bool {
        self.0.layout.contiguous
    }

    /// Tests whether two tensors share an allocation, even if their views do not overlap.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0.storage, &other.0.storage)
    }

    /// Creates a view at element strides and an optional absolute storage offset.
    /// Each address implied by a nonempty view must fit the underlying storage.
    pub fn as_strided(
        &self,
        shape: &[usize],
        strides: &[usize],
        storage_offset: Option<usize>,
    ) -> Result<Self> {
        check_length(shape.len(), strides.len())?;
        let len = numel(shape)?;
        let offset = storage_offset.unwrap_or_else(|| self.storage_offset());
        if len != 0 {
            let last = shape
                .iter()
                .zip(strides)
                .try_fold(offset, |position, (&size, &stride)| {
                    offset_for(position, size - 1, stride)
                })?;
            if last >= self.0.storage.len() {
                return Err(Error::InvalidArgument(
                    "as_strided view would exceed its storage bounds",
                ));
            }
        }
        let layout = Layout::strided(shape.to_vec(), strides.to_vec(), offset, len);
        let output = layout.clone();
        let input = self.0.layout.clone();
        Ok(self.storage_view(layout, move |gradient| {
            as_strided_backward(&input, &output, gradient)
        }))
    }

    /// Returns a contiguous tensor containing the same logical values.
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.clone();
        }
        self.dense_copy_with_shape(self.shape().to_vec())
    }

    /// Changes shape, sharing storage whenever the strides permit it.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        self.reshape_layout(shape.to_vec(), false)
    }

    /// Like reshape, with support for a single inferred dimension written as -1.
    pub fn reshape_inferred(&self, sizes: &[isize]) -> Result<Self> {
        self.reshape_layout(infer_shape(sizes, self.numel())?, false)
    }

    /// Changes shape without copying storage. A single -1 infers that dimension's size.
    pub fn view(&self, sizes: &[isize]) -> Result<Self> {
        self.reshape_layout(infer_shape(sizes, self.numel())?, true)
    }

    fn reshape_layout(&self, shape: Vec<usize>, view_only: bool) -> Result<Self> {
        let len = self.numel();
        check_length(numel(&shape)?, len)?;
        match view_strides(self, &shape) {
            Some(strides) => Ok(self.storage_view(
                Layout::strided(shape, strides, self.storage_offset(), len),
                |gradient| gradient.to_vec(),
            )),
            None if view_only => Err(Error::InvalidArgument(
                "view shape is incompatible with the input strides",
            )),
            None => Ok(self.dense_copy_with_shape(shape)),
        }
    }

    fn dense_copy_with_shape(&self, shape: Vec<usize>) -> Self {
        let storage = match self.0.row_major.get() {
            Some(values) => Rc::from(values.as_ref()),
            None => self.strided_values().collect(),
        };
        Self::operation(
            storage,
            shape,
            vec![Edge::new(self, |gradient| gradient.to_vec())],
        )
    }

    fn storage_view(
        &self,
        layout: Layout,
        pullback: impl Fn(&[f32]) -> Vec<f32> + 'static,
    ) -> Self {
        let requires_grad = self.requires_grad();
        let edges = if requires_grad {
            vec![Edge::new(self, pullback)]
        } else {
            Vec::new()
        };
        Self::storage_node(self.0.storage.clone(), layout, requires_grad, edges)
    }

    // Gradients use logical row-major addresses in the parent, including overlapping views.
    pub(super) fn reindex_view(
        &self,
        layout: Layout,
        logical_strides: Vec<usize>,
        logical_offset: usize,
    ) -> Self {
        let len = self.numel();
        let shape = layout.shape.clone();
        self.storage_view(layout, move |gradient| {
            let mut result = vec![0.0; len];
            for (i, &value) in gradient.iter().enumerate() {
                let index = logical_offset + broadcast_index(i, &shape, &logical_strides);
                result[index] += value;
            }
            result
        })
    }

    /// Broadcasts size-one dimensions using zero strides. A -1 preserves an existing size.
    pub fn expand(&self, sizes: &[isize]) -> Result<Self> {
        let leading = sizes
            .len()
            .checked_sub(self.shape().len())
            .ok_or(Error::InvalidArgument("expand cannot reduce the rank"))?;
        let mut shape = vec![0; sizes.len()];
        let mut strides = vec![0; sizes.len()];
        let mut logical_strides = vec![0; sizes.len()];
        let parent_strides = dense_strides(self.shape());
        for (axis, &size) in sizes.iter().enumerate().rev() {
            let input_axis = axis.checked_sub(leading);
            let input_size = input_axis.map_or(1, |i| self.shape()[i]);
            let target = if size == -1 && input_axis.is_some() {
                input_size
            } else {
                usize::try_from(size)
                    .map_err(|_| Error::InvalidArgument("invalid expanded dimension size"))?
            };
            shape[axis] = target;
            if input_size == target {
                if let Some(i) = input_axis {
                    strides[axis] = self.strides()[i];
                    logical_strides[axis] = parent_strides[i];
                } else if !self.shape().is_empty() {
                    strides[axis] = shape[axis + 1]
                        .checked_mul(strides[axis + 1])
                        .ok_or(Error::ShapeOverflow)?;
                }
            } else if input_size != 1 {
                return Err(Error::InvalidArgument(
                    "expand can only change size-one dimensions",
                ));
            }
        }
        let len = numel(&shape)?;
        let layout = Layout::strided(shape, strides, self.storage_offset(), len);
        Ok(self.reindex_view(layout, logical_strides, 0))
    }

    /// Slices an axis with Python-style bounds and a positive step.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len())?;
        if step == 0 {
            return Err(Error::InvalidArgument("slice step must be positive"));
        }
        let width = self.shape()[axis];
        let start = start.map_or(0, |bound| slice_bound(bound, width));
        let end = end.map_or(width, |bound| slice_bound(bound, width));
        self.slice_axis(axis, start, end, step)
    }

    /// Returns a fixed-length range along the given axis.
    pub fn narrow(&self, dim: isize, start: isize, length: usize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len())?;
        let width = self.shape()[axis];
        let start = if start < 0 {
            width.checked_sub(start.unsigned_abs())
        } else {
            Some(start as usize)
        };
        let (start, end) = start
            .and_then(|start| start.checked_add(length).map(|end| (start, end)))
            .filter(|&(_, end)| end <= width)
            .ok_or(Error::InvalidArgument("narrow range is out of bounds"))?;
        self.slice_axis(axis, start, end, 1)
    }

    fn slice_axis(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let mut shape = self.shape().to_vec();
        shape[axis] = end.saturating_sub(start).div_ceil(step);
        let len = numel(&shape)?;
        let mut strides = self.strides().to_vec();
        let offset = offset_for(self.storage_offset(), start, strides[axis])?;
        strides[axis] = strides[axis]
            .checked_mul(step)
            .ok_or(Error::ShapeOverflow)?;
        let mut logical = dense_strides(self.shape());
        let logical_offset = if len == 0 { 0 } else { start * logical[axis] };
        // Singleton dimensions never advance the logical address.
        logical[axis] = if shape[axis] > 1 && len != 0 {
            logical[axis] * step
        } else {
            0
        };
        let layout = Layout::strided(shape, strides, offset, len);
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Selects one index of an axis and removes that axis from the result.
    pub fn select(&self, dim: isize, index: isize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len())?;
        let width = self.shape()[axis];
        let index = if index < 0 {
            width.checked_sub(index.unsigned_abs())
        } else {
            Some(index as usize)
        }
        .filter(|&index| index < width)
        .ok_or(Error::InvalidArgument("select index is out of range"))?;
        let mut shape = self.shape().to_vec();
        shape.remove(axis);
        let len = numel(&shape)?;
        let mut strides = self.strides().to_vec();
        let offset = offset_for(self.storage_offset(), index, strides.remove(axis))?;
        let mut logical = dense_strides(self.shape());
        let logical_stride = logical.remove(axis);
        let logical_offset = if len == 0 { 0 } else { index * logical_stride };
        let layout = Layout::strided(shape, strides, offset, len);
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Inserts a size-one axis. A negative index counts from the resulting rank.
    pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len() + 1)?;
        let stride = if axis == self.shape().len() {
            1
        } else {
            self.shape()[axis]
                .checked_mul(self.strides()[axis])
                .ok_or(Error::ShapeOverflow)?
        };
        let mut shape = self.shape().to_vec();
        shape.insert(axis, 1);
        let mut strides = self.strides().to_vec();
        strides.insert(axis, stride);
        let layout = Layout::strided(shape, strides, self.storage_offset(), self.numel());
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

    fn squeeze_axes(&self, selected: impl Fn(usize) -> bool) -> Self {
        let (shape, strides) = self
            .shape()
            .iter()
            .copied()
            .zip(self.strides().iter().copied())
            .enumerate()
            .filter_map(|(axis, (size, stride))| {
                (size != 1 || !selected(axis)).then_some((size, stride))
            })
            .unzip();
        let layout = Layout::strided(shape, strides, self.storage_offset(), self.numel());
        self.storage_view(layout, |gradient| gradient.to_vec())
    }

    /// Combines an inclusive range of dimensions using reshape semantics.
    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self> {
        let rank = self.shape().len().max(1);
        let start = normalize_axis(start_dim, rank)?;
        let end = normalize_axis(end_dim, rank)?;
        if start > end {
            return Err(Error::InvalidArgument(
                "flatten dimensions must be in order",
            ));
        }
        if self.shape().is_empty() {
            return self.reshape(&[1]);
        }
        if start == end {
            return Ok(self.clone());
        }
        let mut shape = self.shape()[..start].to_vec();
        shape.push(numel(&self.shape()[start..=end])?);
        shape.extend_from_slice(&self.shape()[end + 1..]);
        self.reshape_layout(shape, false)
    }

    /// Appends a diagonal along the two specified axes as the last dimension.
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        let rank = self.shape().len();
        let first = normalize_axis(dim1, rank)?;
        let second = normalize_axis(dim2, rank)?;
        if first == second {
            return Err(Error::InvalidArgument(
                "diagonal dimensions must be distinct",
            ));
        }
        let (axis, start) = if offset < 0 {
            (first, offset.unsigned_abs())
        } else {
            (second, offset as usize)
        };
        let mut sizes = [self.shape()[first], self.shape()[second]];
        sizes[usize::from(offset >= 0)] = self.shape()[axis].saturating_sub(start);
        let diagonal = sizes[0].min(sizes[1]);
        let dense = dense_strides(self.shape());
        let mut shape = Vec::with_capacity(rank - 1);
        let mut strides = Vec::with_capacity(rank - 1);
        let mut logical = Vec::with_capacity(rank - 1);
        for (i, &stride) in dense.iter().enumerate() {
            if i != first && i != second {
                shape.push(self.shape()[i]);
                strides.push(self.strides()[i]);
                logical.push(stride);
            }
        }
        shape.push(diagonal);
        let len = numel(&shape)?;
        let mut storage_offset = self.storage_offset();
        if diagonal != 0 {
            storage_offset = offset_for(storage_offset, start, self.strides()[axis])?;
        }
        strides.push(
            self.strides()[first]
                .checked_add(self.strides()[second])
                .ok_or(Error::ShapeOverflow)?,
        );
        logical.push(if len != 0 && diagonal > 1 {
            dense[first] + dense[second]
        } else {
            0
        });
        let logical_offset = if len == 0 { 0 } else { start * dense[axis] };
        let layout = Layout::strided(shape, strides, storage_offset, len);
        Ok(self.reindex_view(layout, logical, logical_offset))
    }

    /// Returns sliding windows along an axis and appends the window size as the last dimension.
    pub fn unfold(&self, dim: isize, size: usize, step: usize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        let width = self.shape().get(axis).copied().unwrap_or(1);
        if size > width || step == 0 {
            return Err(Error::InvalidArgument(
                "unfold requires a positive step and a window no larger than the dimension",
            ));
        }
        let mut shape = self.shape().to_vec();
        let mut strides = self.strides().to_vec();
        let mut logical = dense_strides(self.shape());
        if !shape.is_empty() {
            shape[axis] = ((width - size) / step)
                .checked_add(1)
                .ok_or(Error::ShapeOverflow)?;
            strides.push(strides[axis]);
            strides[axis] = strides[axis]
                .checked_mul(step)
                .ok_or(Error::ShapeOverflow)?;
            logical.push(logical[axis]);
            logical[axis] = if shape[axis] > 1 && size != 0 {
                logical[axis]
                    .checked_mul(step)
                    .ok_or(Error::ShapeOverflow)?
            } else {
                0
            };
        } else {
            strides.push(1);
            logical.push(1);
        }
        shape.push(size);
        let len = numel(&shape)?;
        let layout = Layout::strided(shape, strides, self.storage_offset(), len);
        Ok(self.reindex_view(layout, logical, 0))
    }
}

fn as_strided_backward(input: &Layout, output: &Layout, gradient: &[f32]) -> Vec<f32> {
    if input.len == 0 || output.len == 0 {
        return vec![0.0; input.len];
    }
    if input.contiguous {
        let mut result = vec![0.0; input.len];
        for (index, &value) in gradient.iter().enumerate() {
            if let Some(slot) = output
                .position(index)
                .checked_sub(input.offset)
                .and_then(|position| result.get_mut(position))
            {
                *slot += value;
            }
        }
        return result;
    }

    // Split each address's gradient among the logical elements that read it in the input.
    let mut storage: HashMap<usize, (f32, usize)> = HashMap::new();
    for index in 0..input.len {
        storage.entry(input.position(index)).or_default().1 += 1;
    }
    for (index, &value) in gradient.iter().enumerate() {
        if let Some((sum, _)) = storage.get_mut(&output.position(index)) {
            *sum += value;
        }
    }
    (0..input.len)
        .map(|index| {
            let (sum, count) = storage[&input.position(index)];
            sum / count as f32
        })
        .collect()
}

pub(super) fn dense_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (1..shape.len()).rev() {
        // Empty shapes may have large nominal dimensions without addressing storage.
        strides[i - 1] = strides[i].saturating_mul(shape[i].max(1));
    }
    strides
}

fn slice_bound(bound: isize, width: usize) -> usize {
    if bound < 0 {
        width.saturating_sub(bound.unsigned_abs())
    } else {
        (bound as usize).min(width)
    }
}

fn offset_for(base: usize, index: usize, stride: usize) -> Result<usize> {
    index
        .checked_mul(stride)
        .and_then(|offset| base.checked_add(offset))
        .ok_or(Error::ShapeOverflow)
}

fn infer_shape(sizes: &[isize], elements: usize) -> Result<Vec<usize>> {
    let mut inferred = None;
    let shape = sizes
        .iter()
        .enumerate()
        .map(|(axis, &size)| {
            if size == -1 && inferred.is_none() {
                inferred = Some(axis);
                Ok(1)
            } else {
                usize::try_from(size).map_err(|_| Error::InvalidArgument("invalid reshape size"))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let Some(axis) = inferred else {
        return Ok(shape);
    };
    let known = numel(&shape)?;
    if elements.checked_rem(known) != Some(0) {
        return Err(Error::InvalidArgument(
            "cannot infer the requested dimension",
        ));
    }
    let mut shape = shape;
    shape[axis] = elements / known;
    Ok(shape)
}

fn view_strides(input: &Tensor, shape: &[usize]) -> Option<Vec<usize>> {
    let old_shape = input.shape();
    let old_strides = input.strides();
    if old_shape.is_empty() {
        return Some(vec![1; shape.len()]);
    }
    if input.numel() == 0 {
        return Some(if shape == old_shape {
            old_strides.to_vec()
        } else {
            dense_strides(shape)
        });
    }

    // Match one run of adjacent dimensions at a time. A run can be reshaped
    // independently, including a run of zero-stride broadcast dimensions.
    let mut strides = vec![0; shape.len()];
    let mut next = shape.len();
    let mut base = *old_strides.last()?;
    let mut chunk = 1usize;
    for axis in (0..old_shape.len()).rev() {
        chunk *= old_shape[axis];
        if axis != 0
            && (old_shape[axis - 1] == 1 || chunk.checked_mul(base) == Some(old_strides[axis - 1]))
        {
            continue;
        }
        let mut viewed = 1usize;
        while next != 0 && (viewed < chunk || shape[next - 1] == 1) {
            next -= 1;
            strides[next] = viewed.checked_mul(base)?;
            viewed *= shape[next];
        }
        if viewed != chunk {
            return None;
        }
        if axis != 0 {
            base = old_strides[axis - 1];
            chunk = 1;
        }
    }
    (next == 0).then_some(strides)
}
