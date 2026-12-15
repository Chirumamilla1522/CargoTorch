use crate::{is_grad_enabled, numel, DType, Error, IndexedReduction, Result, ScalarValue};

use crate::tensor::{
    axis::normalize_axis,
    broadcast_index, broadcast_shape, broadcast_strides,
    indexed_reduce::{Reducer, ReductionBackward, ReductionPositions, SourceGradient},
    layout::Layout,
    meta::MetaTensor,
    selection::{index_select_offsets, leading_region_offsets, scalar_as_vector, AxisIndex},
};

use super::{
    selection::{check_selection_capacity, check_vector_indices, signed_sizes, validate_scalar},
    TypedTensor,
};

use IndexedReduction::{Max, Mean, Min, Product, Sum};

const BACKWARD_BROADCAST: &str =
    "scatter reduction backward cannot broadcast the index and source shapes";
const BACKWARD_SOURCE_SHAPE: &str =
    "scatter reduction source gradient is incompatible with the source shape";
const INDEX_REDUCTIONS: &str = "index_reduce requires Product, Mean, Min, or Max";
const LEGACY_BACKWARD: &str = "legacy scatter reductions do not support autograd";

#[derive(Clone, Copy)]
enum IndexForm {
    Scatter,
    LegacyScatter,
    Slice,
}

impl TypedTensor {
    /// Reduces elements of the source into destinations selected by the index tensor.
    pub fn scatter_reduce(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<Self> {
        self.indexed_reduce(dim, index, source, IndexForm::Scatter, op, include_self)
    }

    /// Runs the same reduction on this tensor's storage, with autograd recording off.
    pub fn scatter_reduce_(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<()> {
        self.indexed_reduce_(dim, index, source, IndexForm::Scatter, op, include_self)
    }

    /// Reduces whole source slices into destination slices selected by a scalar or vector index.
    pub fn index_reduce(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<Self> {
        self.indexed_reduce(dim, index, source, IndexForm::Slice, op, include_self)
    }

    /// Reduces slices on this tensor's storage, with autograd recording off.
    pub fn index_reduce_(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<()> {
        self.indexed_reduce_(dim, index, source, IndexForm::Slice, op, include_self)
    }

    /// Implements the deprecated tensor-source scatter reduction overload.
    pub fn scatter_reduce_legacy(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
    ) -> Result<Self> {
        check_legacy_reduction(op)?;
        self.indexed_reduce(dim, index, source, IndexForm::LegacyScatter, op, true)
    }

    pub fn scatter_reduce_legacy_(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        op: IndexedReduction,
    ) -> Result<()> {
        check_legacy_reduction(op)?;
        self.indexed_reduce_(dim, index, source, IndexForm::LegacyScatter, op, true)
    }

    /// Implements the deprecated scalar-source scatter reduction overload.
    pub fn scatter_value_reduce_legacy(
        &self,
        dim: isize,
        index: &Self,
        value: ScalarValue,
        op: IndexedReduction,
    ) -> Result<Self> {
        check_legacy_reduction(op)?;
        let source = self.legacy_scalar_source(index, value)?;
        self.indexed_reduce(dim, index, &source, IndexForm::LegacyScatter, op, true)
    }

    pub fn scatter_value_reduce_legacy_(
        &self,
        dim: isize,
        index: &Self,
        value: ScalarValue,
        op: IndexedReduction,
    ) -> Result<()> {
        check_legacy_reduction(op)?;
        let source = self.legacy_scalar_source(index, value)?;
        self.indexed_reduce_(dim, index, &source, IndexForm::LegacyScatter, op, true)
    }

    fn legacy_scalar_source(&self, index: &Self, value: ScalarValue) -> Result<Self> {
        if !self.is_meta() && index.numel() != 0 {
            validate_scalar(value, self.dtype())?;
        }
        Self::full(&[], value, self.dtype(), self.device(), false)?
            .expand(&signed_sizes(index.shape())?)
    }

    fn indexed_reduce(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        form: IndexForm,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<Self> {
        let backward = is_grad_enabled() && (self.requires_grad() || source.requires_grad());
        if backward && self.dtype().is_complex() && !matches!(form, IndexForm::LegacyScatter) {
            return Err(Error::InvalidArgument(
                "indexed reductions do not support complex autograd",
            ));
        }
        let saved = [
            self.saved_version(),
            source.saved_version(),
            index.saved_version(),
        ];
        if self.is_meta() {
            let error = match form {
                IndexForm::Scatter => {
                    scatter_axes(self, dim, index, source)?;
                    scatter_gradient_shape(index, source, op)
                        .err()
                        .filter(|&message| {
                            message != BACKWARD_SOURCE_SHAPE || source.requires_grad()
                        })
                }
                IndexForm::LegacyScatter => {
                    scatter_axes(self, dim, index, source)?;
                    Some(LEGACY_BACKWARD)
                }
                IndexForm::Slice if op == Sum => Some(INDEX_REDUCTIONS),
                IndexForm::Slice => check_slice_reduction(self, dim, index, source)
                    .err()
                    .map(|_| "index_reduce backward requires valid slice indices and source shape"),
            };
            let output = MetaTensor::operation(
                Layout::dense(self.shape().to_vec(), self.numel()),
                self.dtype(),
                [self, source],
                Vec::from(saved),
            )
            .saving_output();
            return Ok(if let Some(message) = error {
                output.with_backward_error(message).into()
            } else {
                output.into()
            });
        }
        let reducer = form.reducer(op, include_self);
        let positions = self.reduction_positions(dim, index, source, form, reducer)?;
        let backward = match form {
            IndexForm::Scatter if backward => scatter_backward(index, source, op, &positions)?,
            IndexForm::LegacyScatter if backward => ReductionBackward {
                input_error: Some(LEGACY_BACKWARD),
                source: SourceGradient::Unsupported(LEGACY_BACKWARD),
            },
            IndexForm::Slice if backward && !include_self && index.dtype() == DType::I32 => {
                let message =
                    "CPU index_reduce backward with include_self=false requires I64 indices";
                ReductionBackward {
                    input_error: Some(message),
                    source: SourceGradient::Unsupported(message),
                }
            }
            _ => ReductionBackward {
                input_error: None,
                source: SourceGradient::Selected,
            },
        };
        Ok(self.reduce_indices_cpu(source, reducer, positions, backward, saved))
    }

    fn indexed_reduce_(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        form: IndexForm,
        op: IndexedReduction,
        include_self: bool,
    ) -> Result<()> {
        if let Self::Meta(input) = self {
            if !matches!(form, IndexForm::Slice) {
                scatter_axes(self, dim, index, source)?;
            }
            input.check_grad_for_write(source.requires_grad())?;
            return input.fill_();
        }
        self.check_index_overlap(source)?;
        self.check_index_overlap(index)?;
        let reducer = form.reducer(op, include_self);
        let positions = self.reduction_positions(dim, index, source, form, reducer)?;
        self.reduce_indices_cpu_(source, reducer, positions)
    }

    fn reduction_positions(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        form: IndexForm,
        reducer: Reducer,
    ) -> Result<ReductionPositions> {
        self.common_device(source, false)?;
        check_selection_capacity(self.numel(), self.dtype())?;
        match form {
            IndexForm::Scatter | IndexForm::LegacyScatter => {
                let axes = scatter_axes(self, dim, index, source)?;
                let dtype = self.dtype();
                let operation = reducer.operation;
                if (dtype.is_complex() && matches!(operation, Min | Max) && index.numel() != 0)
                    || (dtype == DType::C32 && (index.numel() != 0 || operation == Mean))
                    || (dtype == DType::Bool && operation == Mean)
                {
                    return Err(Error::InvalidArgument(
                        "CPU scatter_reduce does not support this dtype and reduction",
                    ));
                }
                check_selection_capacity(index.numel(), dtype)?;
                let destination = index.with_indices(true, |values| axes.offsets(values))?;
                let source = leading_region_offsets(
                    scalar_as_vector(index.shape()),
                    scalar_as_vector(source.shape()),
                )?;
                Ok(ReductionPositions {
                    source,
                    destination,
                })
            }
            IndexForm::Slice => {
                if reducer.operation == Sum {
                    return Err(Error::InvalidArgument(INDEX_REDUCTIONS));
                }
                check_slice_reduction(self, dim, index, source)?;
                let dtype = self.dtype();
                if (dtype == DType::Bool || dtype.is_complex())
                    && (self.shape().len() <= 1
                        || !reducer.include_self
                        || (dtype.is_complex() && matches!(reducer.operation, Min | Max))
                        || (matches!(dtype, DType::Bool | DType::C32) && reducer.operation == Mean))
                {
                    return Err(Error::InvalidArgument(
                        "CPU index_reduce does not support this dtype and reduction",
                    ));
                }
                check_selection_capacity(source.numel(), dtype)?;
                let destination = index.with_indices(false, |values| {
                    index_select_offsets(self.shape(), dim, values, source.numel(), false)
                })?;
                let source = (0..source.numel()).collect();
                Ok(ReductionPositions {
                    source,
                    destination,
                })
            }
        }
    }
}

fn check_legacy_reduction(op: IndexedReduction) -> Result<()> {
    if matches!(op, Sum | Product) {
        Ok(())
    } else {
        Err(Error::InvalidArgument(
            "legacy scatter reductions require Sum or Product",
        ))
    }
}

impl IndexForm {
    fn reducer(self, operation: IndexedReduction, include_self: bool) -> Reducer {
        Reducer {
            operation,
            include_self,
            round_each_write: matches!(self, Self::Slice),
        }
    }
}

fn scatter_axes<'a>(
    input: &'a TypedTensor,
    dim: isize,
    index: &'a TypedTensor,
    source: &TypedTensor,
) -> Result<AxisIndex<'a>> {
    if input.dtype() != source.dtype() {
        return Err(Error::InvalidArgument(
            "scatter_reduce source and destination dtypes must match",
        ));
    }
    if index.numel() != 0 {
        index.check_indices(true, false)?;
        let region = scalar_as_vector(index.shape());
        let source = scalar_as_vector(source.shape());
        if region.len() != source.len() || region.iter().zip(source).any(|(&a, &b)| a > b) {
            return Err(Error::InvalidArgument(
                "index shape exceeds the scatter source shape",
            ));
        }
    }
    AxisIndex::new(input.shape(), index.shape(), dim)
}

fn check_slice_reduction(
    input: &TypedTensor,
    dim: isize,
    index: &TypedTensor,
    source: &TypedTensor,
) -> Result<()> {
    check_vector_indices(index, true)?;
    if input.dtype() != source.dtype() {
        return Err(Error::InvalidArgument(
            "index_reduce source and destination dtypes must match",
        ));
    }
    let axis = normalize_axis(dim, input.shape().len().max(1))?;
    let (dst, src) = (
        scalar_as_vector(input.shape()),
        scalar_as_vector(source.shape()),
    );
    if input.shape().len() != source.shape().len()
        || index.numel() != src.get(axis).copied().unwrap_or(0)
        || dst
            .iter()
            .zip(src)
            .enumerate()
            .any(|(i, (a, b))| i != axis && a != b)
    {
        return Err(Error::InvalidArgument(
            "source and destination slice shapes or index count differ",
        ));
    }
    Ok(())
}

fn scatter_gradient_shape(
    index: &TypedTensor,
    source: &TypedTensor,
    op: IndexedReduction,
) -> std::result::Result<Vec<usize>, &'static str> {
    let shape = match op {
        Product | Min | Max => {
            broadcast_shape(index.shape(), source.shape()).map_err(|_| BACKWARD_BROADCAST)?
        }
        Sum | Mean => index.shape().to_vec(),
    };
    if source.shape().len() > shape.len()
        || !broadcast_shape(source.shape(), &shape).is_ok_and(|combined| combined == shape)
    {
        return Err(BACKWARD_SOURCE_SHAPE);
    }
    Ok(shape)
}

fn scatter_backward(
    index: &TypedTensor,
    source: &TypedTensor,
    op: IndexedReduction,
    positions: &ReductionPositions,
) -> Result<ReductionBackward> {
    let shape = match scatter_gradient_shape(index, source, op) {
        Ok(shape) => shape,
        Err(message) => {
            return Ok(ReductionBackward {
                input_error: (message == BACKWARD_BROADCAST).then_some(message),
                source: SourceGradient::Unsupported(message),
            });
        }
    };
    let source = if shape == index.shape() {
        SourceGradient::Selected
    } else {
        let len = numel(&shape)?;
        if len == 0 {
            return Ok(ReductionBackward {
                input_error: None,
                source: SourceGradient::Selected,
            });
        }
        check_selection_capacity(len, source.dtype())?;
        let source_strides = broadcast_strides(source.shape(), shape.len());
        let index_strides = broadcast_strides(index.shape(), shape.len());
        SourceGradient::Broadcast(
            (0..len)
                .map(|i| {
                    let from = broadcast_index(i, &shape, &source_strides);
                    let to = positions.destination[broadcast_index(i, &shape, &index_strides)];
                    (from, to)
                })
                .collect(),
        )
    };
    Ok(ReductionBackward {
        input_error: None,
        source,
    })
}
