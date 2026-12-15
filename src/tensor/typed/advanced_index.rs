use std::ops::Range;

use crate::{numel, DType, Device, Error, Result};

use crate::tensor::{
    broadcast_index, broadcast_shape, broadcast_strides,
    layout::{dense_strides, view_strides, Layout},
    selection::{checked_index, IndexReadBackward, IndexWrites, Write},
    MetaTensor, SavedVersion,
};

use super::{
    selection::{check_selection_capacity, signed_sizes, validate_scalar},
    TypedTensor,
};

const COMPLEX32_INDEX_PUT: &str = "CPU index_put does not support complex32";

struct AdvancedIndex {
    output: Layout,
    replacement: Range<usize>,
    retained_axes: Vec<usize>,
    indices: Vec<(usize, TypedTensor)>,
}

impl AdvancedIndex {
    fn new(input: &TypedTensor, indices: &[Option<&TypedTensor>]) -> Result<Self> {
        let rank = input.shape().len();
        if indices.len() > rank || indices.is_empty() {
            return Err(Error::InvalidArgument("invalid number of index tensors"));
        }

        let mut axis = 0;
        let mut indexed = Vec::new();
        let mut retained = Vec::new();
        let mut index_shape = Vec::new();
        for index in indices {
            match index {
                None => {
                    retained.push(axis);
                    axis += 1;
                }
                Some(index) if matches!(index.dtype(), DType::I32 | DType::I64) => {
                    if axis >= rank {
                        return Err(Error::InvalidArgument("too many indices for tensor rank"));
                    }
                    index_shape = broadcast_shape(&index_shape, index.shape())?;
                    indexed.push((axis, (*index).clone()));
                    axis += 1;
                }
                Some(mask) if is_advanced_mask(mask.dtype(), input.device()) => {
                    let remaining = input.shape().get(axis..).unwrap_or_default();
                    if !remaining.starts_with(mask.shape()) {
                        return Err(Error::InvalidArgument(
                            "mask shape does not match indexed axes",
                        ));
                    }
                    if mask.shape().is_empty() {
                        if mask.is_meta() {
                            return Err(Error::NoData);
                        }
                        continue;
                    }
                    if !input.is_meta() && mask.is_meta() {
                        return Err(Error::NoData);
                    }
                    let mask = mask.to_dtype(DType::Bool)?;
                    let coordinates = mask.nonzero_numpy()?;
                    index_shape = broadcast_shape(&index_shape, coordinates[0].shape())?;
                    for coordinate in coordinates {
                        indexed.push((axis, coordinate));
                        axis += 1;
                    }
                }
                Some(_) => return Err(Error::InvalidArgument("invalid advanced index dtype")),
            }
        }
        if axis > rank || (indexed.is_empty() && !input.is_meta()) {
            return Err(Error::InvalidArgument("expected at least one indexed axis"));
        }
        retained.extend(axis..rank);

        let before = match (indexed.first(), indexed.last()) {
            (Some((first, _)), Some((last, _))) if last - first + 1 == indexed.len() => *first,
            _ => 0,
        };
        let replacement = before..before + index_shape.len();
        let mut output_shape = axes_values(input.shape(), &retained);
        output_shape.splice(before..before, index_shape);
        let len = numel(&output_shape)?;
        let output =
            advanced_index_layout(input, output_shape, len, &replacement, &retained, &indexed)?;
        Ok(Self {
            output,
            replacement,
            retained_axes: retained,
            indices: indexed,
        })
    }

    fn positions(&self, input: &TypedTensor) -> Result<Vec<usize>> {
        let layout = &self.output;
        check_selection_capacity(layout.len, input.dtype())?;
        if layout.len == 0 {
            return Ok(Vec::new());
        }
        if self.indices.iter().any(|(_, index)| index.is_meta()) {
            return Err(Error::NoData);
        }
        let index_shape = &layout.shape[self.replacement.clone()];
        let input_strides = dense_strides(input.shape());
        let mut indexed_offsets = vec![0; numel(index_shape)?];
        for (axis, index) in &self.indices {
            let strides = broadcast_strides(index.shape(), index_shape.len());
            index.with_indices(false, |values| {
                for (position, offset) in indexed_offsets.iter_mut().enumerate() {
                    let coordinate = values[broadcast_index(position, index_shape, &strides)];
                    *offset += checked_index(coordinate, input.shape()[*axis], true)?
                        * input_strides[*axis];
                }
                Ok(())
            })?;
        }
        let start = self.replacement.start;
        let mut retained_strides = axes_values(&input_strides, &self.retained_axes);
        retained_strides.splice(start..start, std::iter::repeat_n(0, index_shape.len()));
        let inner = numel(&layout.shape[self.replacement.end..])?;
        Ok((0..layout.len)
            .map(|position| {
                let region = position / inner % indexed_offsets.len();
                indexed_offsets[region]
                    + broadcast_index(position, &layout.shape, &retained_strides)
            })
            .collect())
    }
}

impl TypedTensor {
    /// Implements ATen tensor indexing. Each `None` retains the next input axis.
    /// A boolean mask consumes its rank in input axes. Nonadjacent tensor indices
    /// move their broadcast shape to the front of the result.
    pub fn index(&self, indices: &[Option<&Self>]) -> Result<Self> {
        let plan = AdvancedIndex::new(self, indices)?;
        let saved = saved_indices(indices);
        if let Self::Meta(input) = self {
            return Ok(input.indexed_reduction(plan.output, saved).into());
        }
        let positions = plan.positions(self)?;
        let backward = if self.dtype() == DType::C32 {
            IndexReadBackward::Unsupported(COMPLEX32_INDEX_PUT)
        } else {
            IndexReadBackward::InDType
        };
        Ok(with_tensor!(
            self,
            |input| input
                .read_positions_in_layout(plan.output, positions, saved, backward)
                .into(),
            meta | _input | unreachable!("CPU advanced read")
        ))
    }

    /// Implements the ATen integer-only compiler overload with CPU bounds checking.
    pub fn unsafe_index(&self, indices: &[Option<&Self>]) -> Result<Self> {
        if !self.is_meta()
            && indices
                .iter()
                .flatten()
                .any(|index| !matches!(index.dtype(), DType::I32 | DType::I64))
        {
            return Err(Error::InvalidArgument(
                "unsafe_index requires integer indices",
            ));
        }
        self.index(indices)
    }

    /// Writes a broadcastable source into the advanced indexing selection of a copy.
    pub fn index_put(
        &self,
        indices: &[Option<&Self>],
        source: &Self,
        accumulate: bool,
    ) -> Result<Self> {
        self.index_put_op(indices, source, accumulate, None)
    }

    fn index_put_op(
        &self,
        indices: &[Option<&Self>],
        source: &Self,
        accumulate: bool,
        source_backward_error: Option<&'static str>,
    ) -> Result<Self> {
        let output = self.layout().preserved_dense();
        let saved = saved_indices(indices);
        if self.is_meta() {
            return Ok(MetaTensor::operation(output, self.dtype(), [self, source], saved).into());
        }
        let (positions, source) = self.index_put_plan(indices, source, accumulate)?;
        self.write_indexed_result(
            &source,
            positions,
            accumulate,
            saved,
            output,
            source_backward_error,
        )
    }

    /// Implements the compiler overload whose CPU fallback is regular indexed assignment.
    pub fn unsafe_index_put(
        &self,
        indices: &[Option<&Self>],
        source: &Self,
        accumulate: bool,
    ) -> Result<Self> {
        let masked = indices
            .iter()
            .flatten()
            .any(|index| matches!(index.dtype(), DType::Bool | DType::U8));
        let backward_error =
            masked.then_some("unsafe_index_put source backward requires integer indices");
        self.index_put_op(indices, source, accumulate, backward_error)
    }

    /// Writes a source into the advanced indexing selection of this tensor.
    pub fn index_put_(
        &self,
        indices: &[Option<&Self>],
        source: &Self,
        accumulate: bool,
    ) -> Result<()> {
        if let Self::Meta(input) = self {
            input.check_grad_for_write(source.requires_grad())?;
            return input.fill_();
        }
        self.check_index_overlap(source)?;
        for index in indices.iter().flatten() {
            self.check_index_overlap(index)?;
        }
        with_tensor!(
            self,
            |input| input.check_grad_for_write(source.requires_grad()),
            meta | _input | unreachable!("CPU index_put write")
        )?;
        let (positions, source) = self.index_put_plan(indices, source, accumulate)?;
        self.write_indices_cpu_(&source, &positions, accumulate)
    }

    /// Writes values by flattened logical I64 offsets into a copy of this tensor.
    pub fn put(&self, index: &Self, source: &Self, accumulate: bool) -> Result<Self> {
        let output = self.layout().preserved_dense();
        let saved = vec![index.saved_version()];
        if self.is_meta() {
            return Ok(MetaTensor::operation(output, self.dtype(), [self, source], saved).into());
        }
        let positions = self.put_positions(index, source)?;
        self.write_indexed_result(source, positions, accumulate, saved, output, None)
    }

    /// Writes values by flattened logical I64 offsets into this tensor.
    pub fn put_(&self, index: &Self, source: &Self, accumulate: bool) -> Result<()> {
        if let Self::Meta(input) = self {
            input.check_grad_for_write(source.requires_grad())?;
            return input.fill_();
        }
        self.check_index_overlap(source)?;
        self.check_index_overlap(index)?;
        with_tensor!(
            self,
            |input| input.check_write_layout(),
            meta | _input | unreachable!("CPU put write")
        )?;
        let positions = self.put_positions(index, source)?;
        self.write_indices_cpu_(source, &positions, accumulate)
    }

    fn index_put_plan(
        &self,
        indices: &[Option<&Self>],
        source: &Self,
        accumulate: bool,
    ) -> Result<(Vec<usize>, Self)> {
        self.common_device(source, false)?;
        let plan = AdvancedIndex::new(self, indices)?;
        let mut masked_fill = false;
        let source = if !accumulate && source.numel() == 1 {
            let mut supplied = indices.iter().flatten();
            match (supplied.next(), supplied.next()) {
                (Some(mask), None) if mask.dtype() == DType::Bool => {
                    masked_fill = true;
                    validate_scalar(source.item()?, self.dtype())?;
                    source.reshape(&[])?.to_dtype(self.dtype())?
                }
                (Some(mask), None) if mask.dtype() == DType::U8 => {
                    return Err(Error::InvalidArgument(
                        "scalar masked assignment requires a boolean mask",
                    ));
                }
                _ => source.clone(),
            }
        } else {
            source.clone()
        };
        if self.dtype() != source.dtype() {
            return Err(Error::InvalidArgument(
                "index_put source and destination dtypes must match",
            ));
        }
        if self.dtype() == DType::C32 && !masked_fill {
            return Err(Error::InvalidArgument(COMPLEX32_INDEX_PUT));
        }
        let source = source.expand(&signed_sizes(&plan.output.shape)?)?;
        Ok((plan.positions(self)?, source))
    }

    fn put_positions(&self, index: &Self, source: &Self) -> Result<Vec<usize>> {
        self.common_device(index, false)?;
        self.common_device(source, false)?;
        if index.dtype() != DType::I64 || source.dtype() != self.dtype() {
            return Err(Error::InvalidArgument(
                "put requires I64 indices and matching value dtypes",
            ));
        }
        crate::check_length(index.numel(), source.numel())?;
        if self.dtype() == DType::C32 && index.numel() != 0 {
            return Err(Error::InvalidArgument("CPU put does not support complex32"));
        }
        check_selection_capacity(index.numel(), self.dtype())?;
        index.with_indices(false, |values| {
            values
                .iter()
                .map(|&index| checked_index(index, self.numel(), true))
                .collect()
        })
    }

    fn write_indexed_result(
        &self,
        source: &Self,
        positions: Vec<usize>,
        accumulate: bool,
        saved: Vec<SavedVersion>,
        layout: Layout,
        source_backward_error: Option<&'static str>,
    ) -> Result<Self> {
        let writes = IndexWrites {
            source: (0..positions.len()).collect(),
            destination: positions,
            source_backward_error,
        };
        let operation = if accumulate {
            Write::Accumulate
        } else {
            Write::Copy
        };
        self.write_selection(source, writes, operation, saved, layout)
    }

    pub(super) fn check_index_overlap(&self, other: &Self) -> Result<()> {
        self.check_overlap(other, false)
    }

    pub(super) fn check_overlap(&self, other: &Self, allow_full: bool) -> Result<()> {
        if other.is_meta() {
            return Ok(());
        }
        let (left, right) = (self.layout(), other.layout());
        if left.len == 0
            || right.len == 0
            || !left.is_non_overlapping_dense()
            || !right.is_non_overlapping_dense()
            || self.cpu_allocation_id() != other.cpu_allocation_id()
        {
            return Ok(());
        }
        let a = self.dtype().item_size();
        let b = other.dtype().item_size();
        let left = left.offset * a..(left.offset + left.len) * a;
        let right = right.offset * b..(right.offset + right.len) * b;
        if left.start < right.end
            && right.start < left.end
            && (!allow_full || left != right || self.strides() != other.strides())
        {
            return Err(Error::InvalidArgument("in-place write overlaps an input"));
        }
        Ok(())
    }

    pub(super) fn cpu_allocation_id(&self) -> *const () {
        with_tensor!(
            self,
            |input| input.0.storage.allocation_id(),
            meta | _input | unreachable!("CPU storage identity")
        )
    }
}

fn axes_values(values: &[usize], axes: &[usize]) -> Vec<usize> {
    axes.iter().map(|&axis| values[axis]).collect()
}

fn is_advanced_mask(dtype: DType, device: Device) -> bool {
    dtype == DType::Bool
        || dtype
            == if device == Device::Meta {
                DType::I8
            } else {
                DType::U8
            }
}

fn saved_indices(indices: &[Option<&TypedTensor>]) -> Vec<SavedVersion> {
    indices
        .iter()
        .flatten()
        .map(|index| index.saved_version())
        .collect()
}

fn advanced_index_layout(
    input: &TypedTensor,
    shape: Vec<usize>,
    len: usize,
    replacement: &Range<usize>,
    retained: &[usize],
    indices: &[(usize, TypedTensor)],
) -> Result<Layout> {
    if input.is_meta() && (input.numel() == 0 || len == 0) {
        return Ok(Layout::dense(shape, len));
    }
    let index_shape = &shape[replacement.clone()];
    if !input.is_meta()
        && !index_shape.contains(&0)
        && indices.iter().any(|(axis, _)| input.shape()[*axis] == 0)
    {
        return Err(Error::InvalidArgument(
            "index is out of range for an empty axis",
        ));
    }
    let mut src_strides = axes_values(input.strides(), retained);
    src_strides.splice(
        replacement.start..replacement.start,
        std::iter::repeat_n(0, replacement.len()),
    );
    // Meta infers order from the source alone. Its scalar-index path keeps
    // the first strides of the permuted source when it removes indexed axes.
    if input.is_meta() && replacement.is_empty() {
        let mut axes: Vec<_> = (0..input.shape().len()).collect();
        if indices.windows(2).any(|pair| pair[1].0 != pair[0].0 + 1) {
            axes = indices
                .iter()
                .map(|(axis, _)| *axis)
                .chain(retained.iter().copied())
                .collect();
        }
        src_strides = axes_values(input.strides(), &axes[..shape.len()]);
    }
    let src = Layout::strided(shape.clone(), src_strides, 0, len);
    if input.is_meta() {
        return Ok(Layout::ordered_dense(shape, len, &[&src]));
    }
    let index_len = numel(index_shape)?;
    let index_sizes = signed_sizes(index_shape)?;
    let layouts = indices
        .iter()
        .map(|(_, index)| {
            let layout = index.layout().expanded(&index_sizes)?;
            let layout = if index.dtype() == DType::I32 {
                layout.preserved_dense()
            } else {
                layout
            };
            let mut sizes = vec![1; shape.len()];
            sizes[replacement.clone()].copy_from_slice(index_shape);
            let strides = view_strides(&layout, &sizes).unwrap_or_else(|| dense_strides(&sizes));
            Ok(Layout::strided(sizes, strides, 0, index_len))
        })
        .collect::<Result<Vec<_>>>()?;
    let sources: Vec<_> = std::iter::once(&src).chain(&layouts).collect();
    Ok(Layout::iterator_dense(shape, len, &sources))
}
