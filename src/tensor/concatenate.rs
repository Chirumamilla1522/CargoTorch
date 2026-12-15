use crate::{check_length, numel, Device, Error, Result, TensorElement};

use super::{axis::normalize_axis, layout::Layout, views::slice_bound, CpuTensor, Edge};

impl<T: TensorElement> CpuTensor<T> {
    /// Joins tensors along an existing axis. Rank-one empty tensors are ignored.
    pub fn cat(tensors: &[Self], dim: isize) -> Result<Self> {
        let (axis, layout) = cat_layout(
            tensors.iter().map(|tensor| &tensor.0.layout),
            dim,
            Device::Cpu,
        )?;
        Self::cat_in_layout(tensors, axis, layout)
    }

    pub(super) fn cat_in_layout(tensors: &[Self], axis: usize, layout: Layout) -> Result<Self> {
        if layout.len == 0 {
            let edges = tensors
                .iter()
                .filter(|tensor| tensor.requires_grad())
                .map(|tensor| Edge::new(tensor, |_| Vec::new()))
                .collect();
            return Ok(Self::operation_with_layout([].into(), layout, edges));
        }
        let inner = numel(&layout.shape[axis + 1..])?;
        let row = layout.shape[axis] * inner;
        let mut values = vec![T::ZERO; layout.len];
        let mut edges = Vec::new();
        let mut offset = 0;
        for tensor in tensors {
            let block = if tensor.shape() == [0] {
                0
            } else {
                tensor.shape()[axis] * inner
            };
            if block != 0 {
                let data = tensor.data();
                if layout.contiguous {
                    for (output, input) in
                        values.chunks_exact_mut(row).zip(data.chunks_exact(block))
                    {
                        output[offset..offset + block].copy_from_slice(input);
                    }
                } else {
                    for (i, input) in data.chunks_exact(block).enumerate() {
                        let start = i * row + offset;
                        for (j, &value) in input.iter().enumerate() {
                            values[layout.position(start + j)] = value;
                        }
                    }
                }
            }
            if tensor.requires_grad() {
                let size = tensor.numel();
                edges.push(Edge::new(tensor, move |gradient| {
                    let mut result = Vec::with_capacity(size);
                    if block != 0 {
                        for input in gradient.chunks_exact(row) {
                            result.extend_from_slice(&input[offset..offset + block]);
                        }
                    }
                    result
                }));
            }
            offset += block;
        }
        Ok(Self::operation_with_layout(values.into(), layout, edges))
    }

    /// Joins equal-shaped tensors along a new axis.
    pub fn stack(tensors: &[Self], dim: isize) -> Result<Self> {
        let (axis, shape) = stack_shape(tensors.iter().map(Self::shape), dim)?;
        if axis + 1 < shape.len() {
            return Self::cat(tensors, dim)?.reshape(&shape);
        }
        let inputs = tensors
            .iter()
            .map(|tensor| tensor.unsqueeze(dim))
            .collect::<Result<Vec<_>>>()?;
        Self::cat(&inputs, dim)
    }

    /// Splits the tensor into storage-sharing pieces of at most `size` elements along an axis.
    pub fn split(&self, size: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Size(size), dim)
    }

    /// Splits at the given lengths, including zero-length pieces.
    pub fn split_with_sizes(&self, sizes: &[usize], dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Sizes(sizes), dim)
    }

    /// Splits into up to `chunks` views of equal length except for the last view.
    pub fn chunk(&self, chunks: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Chunks(chunks), dim)
    }

    /// Splits the axis into exactly `sections` parts, larger ones first.
    pub fn tensor_split(&self, sections: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Sections(sections), dim)
    }

    /// Splits at each boundary, applying the same bounds rules as a slice.
    pub fn tensor_split_at(&self, indices: &[isize], dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Indices(indices), dim)
    }

    fn split_views(&self, split: Split<'_>, dim: isize) -> Result<Vec<Self>> {
        split.views(self.shape(), dim, |axis, from, to| {
            self.slice_axis(axis, from, to, 1)
        })
    }

    /// Returns one storage-sharing view for each index of the given axis, removing that axis.
    pub fn unbind(&self, dim: isize) -> Result<Vec<Self>> {
        unbind_views(self.shape(), dim, |axis, index| {
            self.select_axis(axis, index)
        })
    }
}

pub(super) fn cat_layout<'a>(
    layouts: impl Iterator<Item = &'a Layout> + Clone,
    dim: isize,
    device: Device,
) -> Result<(usize, Layout)> {
    let (axis, shape) = cat_shape(layouts.clone().map(|layout| layout.shape.as_slice()), dim)?;
    let len = numel(&shape)?;
    let order: &[usize] = match shape.len() {
        4 => &[1, 3, 2, 0],
        5 => &[1, 4, 3, 2, 0],
        _ => return Ok((axis, Layout::dense(shape, len))),
    };
    if !layouts
        .into_iter()
        .all(|layout| channels_last_like(layout, order, device))
    {
        return Ok((axis, Layout::dense(shape, len)));
    }
    let mut strides = vec![0; shape.len()];
    let mut stride = 1;
    for &axis in order {
        strides[axis] = stride;
        stride *= shape[axis];
    }
    Ok((axis, Layout::strided(shape, strides, 0, len)))
}

fn channels_last_like(layout: &Layout, order: &[usize], device: Device) -> bool {
    if layout.shape.len() != order.len() || layout.len == 0 || layout.strides[1] == 0 {
        return false;
    }
    let mut minimum = 0;
    for &axis in order {
        let (size, stride) = (layout.shape[axis], layout.strides[axis]);
        if stride < minimum || (axis == 0 && minimum == layout.strides[1]) {
            return false;
        }
        // PyTorch's Meta reference multiplies the bound when the stride exceeds
        // one. The native CPU implementation uses the dimension size instead.
        let scale = if device == Device::Meta {
            stride > 1
        } else {
            size > 1
        };
        minimum = if scale {
            stride.saturating_mul(size)
        } else {
            stride
        };
    }
    true
}

fn cat_shape<'a>(
    mut shapes: impl Iterator<Item = &'a [usize]> + Clone,
    dim: isize,
) -> Result<(usize, Vec<usize>)> {
    if shapes.clone().next().is_none() || shapes.clone().any(<[usize]>::is_empty) {
        return Err(Error::InvalidArgument(
            "cat requires a nonempty list of nonscalar tensors",
        ));
    }
    let Some(reference) = shapes.clone().find(|&shape| shape != [0]) else {
        return Ok((0, vec![0]));
    };
    let axis = normalize_axis(dim, reference.len())?;
    let width = shapes.try_fold(0usize, |width, shape| {
        if shape == [0] {
            return Ok(width);
        }
        if shape.len() != reference.len()
            || shape[..axis] != reference[..axis]
            || shape[axis + 1..] != reference[axis + 1..]
        {
            return Err(Error::InvalidArgument(
                "cat shapes must match outside the concatenation axis",
            ));
        }
        width.checked_add(shape[axis]).ok_or(Error::ShapeOverflow)
    })?;
    let mut shape = reference.to_vec();
    shape[axis] = width;
    Ok((axis, shape))
}

pub(super) fn stack_shape<'a>(
    mut shapes: impl Iterator<Item = &'a [usize]>,
    dim: isize,
) -> Result<(usize, Vec<usize>)> {
    let reference = shapes.next().ok_or(Error::InvalidArgument(
        "stack requires a nonempty tensor list",
    ))?;
    let axis = normalize_axis(dim, reference.len() + 1)?;
    let mut count = 1;
    for shape in shapes {
        if shape != reference {
            return Err(Error::InvalidArgument("stack shapes must match"));
        }
        count += 1;
    }
    let mut shape = reference.to_vec();
    shape.insert(axis, count);
    Ok((axis, shape))
}

pub(super) enum Split<'a> {
    Size(usize),
    Sizes(&'a [usize]),
    Chunks(usize),
    Sections(usize),
    Indices(&'a [isize]),
}

impl Split<'_> {
    pub fn views<T>(
        self,
        shape: &[usize],
        dim: isize,
        mut make_view: impl FnMut(usize, usize, usize) -> Result<T>,
    ) -> Result<Vec<T>> {
        let axis = normalize_axis(dim, shape.len())?;
        let width = shape[axis];
        let mut slice = |start, end| make_view(axis, start, end);
        match self {
            Self::Size(size) => {
                if width == 0 {
                    return Ok(vec![slice(0, 0)?]);
                }
                if size == 0 {
                    return Err(Error::InvalidArgument(
                        "split size must be positive for a nonempty axis",
                    ));
                }
                split_lengths(
                    (0..width)
                        .step_by(size)
                        .map(|start| size.min(width - start)),
                    width.div_ceil(size),
                    slice,
                )
            }
            Self::Sizes(sizes) => {
                let total = sizes
                    .iter()
                    .try_fold(0usize, |total, &size| total.checked_add(size))
                    .ok_or(Error::ShapeOverflow)?;
                check_length(width, total)?;
                split_lengths(sizes.iter().copied(), sizes.len(), slice)
            }
            Self::Chunks(chunks) => {
                if chunks == 0 {
                    return Err(Error::InvalidArgument("chunks must be positive"));
                }
                if width == 0 {
                    split_lengths(std::iter::repeat_n(0, chunks), chunks, slice)
                } else {
                    Self::Size(width.div_ceil(chunks)).views(shape, dim, make_view)
                }
            }
            Self::Sections(sections) => {
                if sections == 0 {
                    return Err(Error::InvalidArgument("sections must be positive"));
                }
                let shorter = width / sections;
                let extra = width % sections;
                let sizes = (0..sections).map(|i| shorter + usize::from(i < extra));
                split_lengths(sizes, sections, slice)
            }
            Self::Indices(indices) => {
                let mut pieces = reserve_views(indices.len() + 1)?;
                let mut start = 0;
                for &index in indices {
                    let end = slice_bound(index, width);
                    pieces.push(slice(start, end)?);
                    start = end;
                }
                pieces.push(slice(start, width)?);
                Ok(pieces)
            }
        }
    }
}

fn split_lengths<T>(
    lengths: impl Iterator<Item = usize>,
    count: usize,
    mut slice: impl FnMut(usize, usize) -> Result<T>,
) -> Result<Vec<T>> {
    let mut pieces = reserve_views(count)?;
    let mut start = 0;
    for length in lengths {
        let end = start + length;
        pieces.push(slice(start, end)?);
        start = end;
    }
    Ok(pieces)
}

pub(super) fn unbind_views<T>(
    shape: &[usize],
    dim: isize,
    mut select: impl FnMut(usize, usize) -> Result<T>,
) -> Result<Vec<T>> {
    let axis = normalize_axis(dim, shape.len())?;
    let width = shape[axis];
    let mut pieces = reserve_views(width)?;
    for i in 0..width {
        pieces.push(select(axis, i)?);
    }
    Ok(pieces)
}

fn reserve_views<T>(count: usize) -> Result<Vec<T>> {
    let mut pieces = Vec::new();
    pieces
        .try_reserve_exact(count)
        .map_err(|_| Error::ShapeOverflow)?;
    Ok(pieces)
}
