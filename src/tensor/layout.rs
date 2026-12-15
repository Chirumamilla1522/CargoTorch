use std::collections::HashMap;
use std::rc::Rc;

use crate::{check_length, is_grad_enabled, numel, Error, Result, TensorElement};

use super::{axis::normalize_axis, broadcast_index, CpuTensor, Edge, SavedVersion, Storage, View};

#[derive(Clone, Debug)]
pub(super) struct Layout {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
    pub len: usize,
    pub contiguous: bool,
    pub conjugated: bool,
    pub negated: bool,
}

impl Layout {
    pub fn dense(shape: Vec<usize>, len: usize) -> Self {
        Self {
            strides: dense_strides(&shape),
            shape,
            offset: 0,
            len,
            contiguous: true,
            conjugated: false,
            negated: false,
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
            conjugated: false,
            negated: false,
        }
    }

    pub fn position(&self, index: usize) -> usize {
        if self.contiguous {
            self.offset + index
        } else {
            self.offset + broadcast_index(index, &self.shape, &self.strides)
        }
    }

    pub fn logical_value<T: TensorElement>(&self, value: T) -> T {
        let value = if self.conjugated {
            value.conjugate()
        } else {
            value
        };
        if self.negated {
            value.negate()
        } else {
            value
        }
    }

    pub fn has_transform(&self) -> bool {
        self.conjugated || self.negated
    }

    pub fn is_non_overlapping_dense(&self) -> bool {
        if self.contiguous {
            return true;
        }
        let mut axes: Vec<_> = self
            .shape
            .iter()
            .copied()
            .zip(self.strides.iter().copied())
            .filter(|&(size, _)| size > 1)
            .collect();
        axes.sort_unstable_by_key(|&(_, stride)| stride);
        let mut expected = 1;
        for (size, stride) in axes {
            if stride != expected {
                return false;
            }
            expected *= size;
        }
        true
    }

    /// Dense output with the stride order preferred by broadcastable operands.
    pub fn ordered_dense(shape: Vec<usize>, len: usize, inputs: &[&Self]) -> Self {
        if inputs.iter().all(|input| input.contiguous) {
            return Self::dense(shape, len);
        }
        let axes = Self::stride_order(&shape, inputs);
        let mut strides = vec![0; shape.len()];
        let mut stride = 1usize;
        for axis in axes {
            strides[axis] = stride;
            stride = stride.saturating_mul(shape[axis].max(1));
        }
        Self::strided(shape, strides, 0, len)
    }

    pub fn iterator_dense(shape: Vec<usize>, len: usize, inputs: &[&Self]) -> Self {
        if inputs.iter().all(|input| input.shape == shape) {
            if inputs.iter().all(|input| input.contiguous) {
                return Self::dense(shape, len);
            }
            if let &[n, c, h, w] = shape.as_slice() {
                let channels_last = vec![c * h * w, 1, c * w, c];
                if inputs.iter().all(|input| {
                    [n, c, h, w]
                        .into_iter()
                        .zip(&input.strides)
                        .zip(&channels_last)
                        .all(|((size, actual), expected)| size == 1 || actual == expected)
                }) {
                    return Self::strided(shape, channels_last, 0, len);
                }
            }
            if let Some(first) = inputs.first() {
                if first.is_non_overlapping_dense()
                    && inputs.iter().all(|input| input.strides == first.strides)
                {
                    return Self::strided(shape, first.strides.clone(), 0, len);
                }
            }
        }
        let axes = Self::stride_order(&shape, inputs);
        if axes.iter().rev().copied().eq(0..shape.len()) {
            return Self::dense(shape, len);
        }
        let mut strides = vec![0; shape.len()];
        let mut stride = 1usize;
        for axis in axes {
            strides[axis] = stride;
            stride = stride.saturating_mul(shape[axis]);
        }
        Self::strided(shape, strides, 0, len)
    }

    fn stride_order(shape: &[usize], inputs: &[&Self]) -> Vec<usize> {
        let rank = shape.len();
        let effective: Vec<Vec<usize>> = inputs
            .iter()
            .map(|input| {
                let leading = rank - input.shape.len();
                let mut strides = vec![0; leading];
                strides.extend(input.shape.iter().zip(&input.strides).enumerate().map(
                    |(axis, (&size, &stride))| {
                        if size == shape[axis + leading] {
                            stride
                        } else {
                            0
                        }
                    },
                ));
                strides
            })
            .collect();
        let mut axes: Vec<_> = (0..rank).rev().collect();
        // Ambiguous broadcast strides leave the default order in place.
        for i in 1..rank {
            let mut position = i;
            let mut previous = i;
            while previous > 0 {
                previous -= 1;
                let (left, right) = (axes[previous], axes[position]);
                let order = effective.iter().find_map(|strides| {
                    let (a, b) = (strides[left], strides[right]);
                    if a == 0 || b == 0 {
                        None
                    } else if a != b {
                        Some(a.cmp(&b))
                    } else {
                        (shape[left] > shape[right]).then_some(std::cmp::Ordering::Greater)
                    }
                });
                match order {
                    Some(std::cmp::Ordering::Greater) => {
                        axes.swap(previous, position);
                        position = previous;
                    }
                    Some(std::cmp::Ordering::Less) => break,
                    _ => {}
                }
            }
        }
        axes
    }

    pub fn expanded(&self, sizes: &[isize]) -> Result<Self> {
        let leading = sizes
            .len()
            .checked_sub(self.shape.len())
            .ok_or(Error::InvalidArgument("expand cannot reduce the rank"))?;
        let mut shape = vec![0; sizes.len()];
        let mut strides = vec![0; sizes.len()];
        for (axis, &size) in sizes.iter().enumerate().rev() {
            let input_axis = axis.checked_sub(leading);
            let input_size = input_axis.map_or(1, |i| self.shape[i]);
            let target = if size == -1 && input_axis.is_some() {
                input_size
            } else {
                usize::try_from(size)
                    .map_err(|_| Error::InvalidArgument("invalid expanded dimension size"))?
            };
            shape[axis] = target;
            if input_size == target {
                if let Some(i) = input_axis {
                    strides[axis] = self.strides[i];
                } else if !self.shape.is_empty() {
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
        let layout = Layout::strided(shape, strides, self.offset, len);
        Ok(layout)
    }

    pub fn preserved_dense(&self) -> Self {
        if self.is_non_overlapping_dense() {
            return Self::strided(self.shape.clone(), self.strides.clone(), 0, self.len);
        }
        Self::ordered_dense(self.shape.clone(), self.len, &[self])
    }
}

impl<T: TensorElement> CpuTensor<T> {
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
    pub fn shares_storage<U: TensorElement>(&self, other: &CpuTensor<U>) -> bool {
        self.0.storage.allocation_id() == other.0.storage.allocation_id()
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

    /// Copies values to independent storage, preserving the input's stride order.
    /// Rust's `Clone` creates an alias to the existing tensor instead.
    pub fn clone_tensor(&self) -> Self {
        let (layout, values) = self.copy_preserving_order(std::convert::identity);
        let recording = is_grad_enabled() && self.requires_grad();
        let edges = if recording {
            vec![Edge::new(self, |gradient| gradient.to_vec())]
        } else {
            Vec::new()
        };
        Self::storage_node(Storage::new(values), layout, recording, None, edges)
    }

    pub(super) fn convert_values<U: TensorElement>(&self) -> CpuTensor<U> {
        let (layout, values) =
            self.copy_preserving_order(|value| U::from_scalar(value.to_scalar()));
        let recording = is_grad_enabled() && self.requires_grad() && U::DTYPE.is_differentiable();
        let edges = if recording {
            vec![Edge::cast(self, |gradient: &[U]| {
                gradient
                    .iter()
                    .map(|&value| T::from_scalar(value.to_scalar()))
                    .collect()
            })]
        } else {
            Vec::new()
        };
        CpuTensor::storage_node(Storage::new(values), layout, recording, None, edges)
    }

    fn copy_preserving_order<U: TensorElement>(
        &self,
        convert: impl Fn(T) -> U,
    ) -> (Layout, Rc<[U]>) {
        let input = &self.0.layout;
        let output = input.preserved_dense();
        if input.len == 0 {
            return (output, Rc::from([]));
        }
        let source = self.0.storage.values();
        let convert = |value| convert(input.logical_value(value));
        let values = if input.is_non_overlapping_dense() {
            source[input.offset..input.offset + input.len]
                .iter()
                .copied()
                .map(convert)
                .collect()
        } else if output.contiguous {
            (0..input.len)
                .map(|i| convert(source[input.position(i)]))
                .collect()
        } else {
            let mut values = vec![U::ZERO; input.len];
            for i in 0..input.len {
                values[output.position(i)] = convert(source[input.position(i)]);
            }
            values.into()
        };
        (output, values)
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

    pub(super) fn reshape_layout(&self, shape: Vec<usize>, view_only: bool) -> Result<Self> {
        let len = self.numel();
        check_length(numel(&shape)?, len)?;
        match view_strides(&self.0.layout, &shape) {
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
        let storage = Rc::from(self.data().as_ref());
        Self::operation(
            storage,
            shape,
            vec![Edge::new(self, |gradient| gradient.to_vec())],
        )
    }

    pub(super) fn storage_view(
        &self,
        mut layout: Layout,
        pullback: impl Fn(&[T]) -> Vec<T> + 'static,
    ) -> Self {
        layout.conjugated = self.is_conj();
        layout.negated = self.0.layout.negated;
        self.storage_view_with_transform(layout, pullback)
    }

    pub(super) fn storage_view_with_transform(
        &self,
        layout: Layout,
        pullback: impl Fn(&[T]) -> Vec<T> + 'static,
    ) -> Self {
        self.typed_storage_view(self.0.storage.clone(), layout, pullback)
    }

    pub(super) fn typed_storage_view<U: TensorElement>(
        &self,
        storage: Rc<Storage<U>>,
        layout: Layout,
        pullback: impl Fn(&[U]) -> Vec<T> + 'static,
    ) -> CpuTensor<U> {
        let requires_grad = self.requires_grad();
        let recording = is_grad_enabled();
        let edges = if requires_grad && recording {
            vec![Edge::cast(self, pullback)]
        } else {
            Vec::new()
        };
        let view = View {
            source: self.0.clone(),
            no_grad_version: (!recording).then(|| SavedVersion::new(&self.0.storage)),
        };
        CpuTensor::storage_node(storage, layout, !edges.is_empty(), Some(view), edges)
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
            let mut result = vec![T::OpMath::ZERO; len];
            for (i, &value) in gradient.iter().enumerate() {
                let index = logical_offset + broadcast_index(i, &shape, &logical_strides);
                result[index] = result[index].accumulate(value.to_opmath());
            }
            result.into_iter().map(T::from_opmath).collect()
        })
    }

    /// Broadcasts size-one dimensions using zero strides. A -1 preserves an existing size.
    pub fn expand(&self, sizes: &[isize]) -> Result<Self> {
        let layout = self.0.layout.expanded(sizes)?;
        let leading = sizes.len() - self.shape().len();
        let mut logical_strides = vec![0; leading];
        logical_strides.extend(
            self.shape()
                .iter()
                .zip(dense_strides(self.shape()))
                .zip(&layout.shape[leading..])
                .map(|((&size, stride), &target)| if size == target { stride } else { 0 }),
        );
        Ok(self.reindex_view(layout, logical_strides, 0))
    }
}

fn as_strided_backward<T: TensorElement>(
    input: &Layout,
    output: &Layout,
    gradient: &[T],
) -> Vec<T> {
    if input.len == 0 || output.len == 0 {
        return vec![T::ZERO; input.len];
    }
    if input.contiguous {
        let mut result = vec![T::OpMath::ZERO; input.len];
        for (index, &value) in gradient.iter().enumerate() {
            if let Some(slot) = output
                .position(index)
                .checked_sub(input.offset)
                .and_then(|position| result.get_mut(position))
            {
                *slot = slot.accumulate(value.to_opmath());
            }
        }
        return result.into_iter().map(T::from_opmath).collect();
    }

    // Split each address's gradient among the logical elements that read it in the input.
    let mut storage: HashMap<usize, (T::OpMath, usize)> = HashMap::new();
    for index in 0..input.len {
        storage.entry(input.position(index)).or_default().1 += 1;
    }
    for (index, &value) in gradient.iter().enumerate() {
        if let Some((sum, _)) = storage.get_mut(&output.position(index)) {
            *sum = sum.accumulate(value.to_opmath());
        }
    }
    (0..input.len)
        .map(|index| {
            let (sum, count) = storage[&input.position(index)];
            T::from_opmath(sum.divide_count(count))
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

pub(super) fn offset_for(base: usize, index: usize, stride: usize) -> Result<usize> {
    index
        .checked_mul(stride)
        .and_then(|offset| base.checked_add(offset))
        .ok_or(Error::ShapeOverflow)
}

pub(super) fn strided_span(
    shape: &[usize],
    strides: &[usize],
    offset: usize,
    len: usize,
) -> Result<usize> {
    if len == 0 {
        return Ok(0);
    }
    let last = shape
        .iter()
        .zip(strides)
        .try_fold(offset, |position, (&size, &stride)| {
            offset_for(position, size - 1, stride)
        })?;
    last.checked_add(1).ok_or(Error::ShapeOverflow)
}

pub(super) fn infer_shape(sizes: &[isize], elements: usize) -> Result<Vec<usize>> {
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

pub(super) fn view_strides(input: &Layout, shape: &[usize]) -> Option<Vec<usize>> {
    let old_shape = &input.shape;
    let old_strides = &input.strides;
    if old_shape.is_empty() {
        return Some(vec![1; shape.len()]);
    }
    if input.len == 0 {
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
