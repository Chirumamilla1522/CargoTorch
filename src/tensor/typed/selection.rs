use crate::{numel, DType, Error, Result, ScalarValue};

use super::super::{
    axis::normalize_axis,
    broadcast_shape,
    layout::Layout,
    selection::{
        checked_index, index_select_offsets, leading_region_offsets, scalar_as_vector, AxisIndex,
        IndexWrites, Write, SCATTER_GRAD_SHAPE,
    },
    MetaTensor, SavedVersion,
};
use super::TypedTensor;

impl TypedTensor {
    /// Gathers values along an axis using a same-rank I32 or I64 tensor.
    pub fn gather(&self, dim: isize, index: &Self) -> Result<Self> {
        let plan = AxisIndex::new(self.shape(), index.shape(), dim)?;
        index.check_indices(true, true)?;
        let saved = vec![self.saved_version(), index.saved_version()];
        if let Self::Meta(input) = self {
            return Ok(input.indexed_reduction(index.dense_layout(), saved).into());
        }
        check_selection_capacity(index.numel(), self.dtype())?;
        let positions = index.with_indices(true, |data| plan.offsets(data))?;
        Ok(self.read_selection(index.shape(), positions, saved))
    }

    /// Reads a row-major flat tensor at I64 indices, with negative indices counted from the end.
    pub fn take(&self, index: &Self) -> Result<Self> {
        index.check_indices(false, false)?;
        if self.numel() == 0 && index.numel() != 0 {
            return Err(Error::InvalidArgument(
                "cannot take values from an empty tensor",
            ));
        }
        let saved = vec![self.saved_version(), index.saved_version()];
        if let Self::Meta(input) = self {
            return Ok(input.indexed_reduction(index.dense_layout(), saved).into());
        }
        check_selection_capacity(index.numel(), self.dtype())?;
        let positions = index.with_indices(false, |data| {
            data.iter()
                .map(|&index| checked_index(index, self.numel(), true))
                .collect()
        })?;
        Ok(self.read_selection(index.shape(), positions, saved))
    }

    /// Gathers along an axis after broadcasting the non-indexed dimensions.
    pub fn take_along_dim(&self, index: &Self, dim: Option<isize>) -> Result<Self> {
        self.common_device(index, false)?;
        let Some(dim) = dim else {
            return self.view(&[-1])?.gather(0, &index.view(&[-1])?);
        };
        if self.shape().is_empty() || self.shape().len() != index.shape().len() {
            return Err(Error::InvalidArgument(
                "take_along_dim requires equal positive ranks",
            ));
        }
        index.check_indices(false, false)?;
        let axis = normalize_axis(dim, self.shape().len())?;
        let mut input = self.shape().to_vec();
        input[axis] = index.shape()[axis];
        let output = broadcast_shape(&input, index.shape())?;
        input.clone_from(&output);
        input[axis] = self.shape()[axis];
        let input = signed_sizes(&input)?;
        let output = signed_sizes(&output)?;
        self.expand(&input)?.gather(dim, &index.expand(&output)?)
    }

    /// Selects entire slices using a scalar or vector of I32 or I64 indices.
    pub fn index_select(&self, dim: isize, index: &Self) -> Result<Self> {
        let mut shape = self.shape().to_vec();
        let saved = vec![index.saved_version()];
        if let Self::Meta(input) = self {
            if !shape.is_empty() {
                let axis = normalize_axis(dim, shape.len())?;
                shape[axis] = index.numel();
            }
            let len = numel(&shape)?;
            return Ok(input
                .indexed_reduction(Layout::dense(shape, len), saved)
                .into());
        }
        let axis = normalize_axis(dim, shape.len().max(1))?;
        check_vector_indices(index, true)?;
        if shape.is_empty() {
            if index.numel() != 1 {
                return Err(Error::InvalidArgument(
                    "selecting from a scalar requires one index",
                ));
            }
        } else {
            shape[axis] = index.numel();
        }
        let len = numel(&shape)?;
        check_selection_capacity(len, self.dtype())?;
        let positions = index.with_indices(false, |data| {
            index_select_offsets(self.shape(), dim, data, len, false)
        })?;
        Ok(self.read_selection(&shape, positions, saved))
    }

    fn read_selection(
        &self,
        shape: &[usize],
        positions: Vec<usize>,
        saved: Vec<SavedVersion>,
    ) -> Self {
        with_tensor!(
            self,
            |input| input
                .read_positions(shape.to_vec(), positions, saved, None)
                .into(),
            meta | _input | unreachable!("dispatched Meta index selection above")
        )
    }

    /// Adds source values at the positions described by the index tensor.
    pub fn scatter_add(&self, dim: isize, index: &Self, source: &Self) -> Result<Self> {
        self.scatter_op(dim, index, source, Write::Add(ScalarValue::Integer(1)))
    }

    /// Replaces values at the positions described by the index tensor.
    pub fn scatter(&self, dim: isize, index: &Self, source: &Self) -> Result<Self> {
        self.scatter_op(dim, index, source, Write::Copy)
    }

    /// Fills positions along one axis using an I32 or I64 index tensor.
    pub fn scatter_value(&self, dim: isize, index: &Self, value: ScalarValue) -> Result<Self> {
        index.check_indices(true, true)?;
        let plan = AxisIndex::new(self.shape(), index.shape(), dim)?;
        let layout = self.dense_layout();
        if let Self::Meta(input) = self {
            return Ok(input
                .reduction(layout, self.dtype(), vec![index.saved_version()], false)
                .into());
        }
        if index.numel() != 0 {
            validate_scalar(value, self.dtype())?;
        }
        check_selection_capacity(index.numel(), self.dtype())?;
        let positions = index.with_indices(true, |data| plan.offsets(data))?;
        Ok(self.fill_selection(layout, positions, value, index.saved_version()))
    }

    /// Fills whole slices at I64 indices, wrapping negative indices.
    pub fn index_fill(&self, dim: isize, index: &Self, value: ScalarValue) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        let layout = self.layout().preserved_dense();
        if let Self::Meta(input) = self {
            return Ok(input
                .reduction(layout, self.dtype(), vec![index.saved_version()], false)
                .into());
        }
        check_vector_indices(index, false)?;
        if index.numel() != 0 {
            validate_scalar(value, self.dtype())?;
        }
        let mut shape = scalar_as_vector(self.shape()).to_vec();
        shape[axis] = index.numel();
        let count = numel(&shape)?;
        check_selection_capacity(count, self.dtype())?;
        let positions = index.with_indices(false, |data| {
            index_select_offsets(self.shape(), dim, data, count, true)
        })?;
        Ok(self.fill_selection(layout, positions, value, index.saved_version()))
    }

    fn fill_selection(
        &self,
        layout: Layout,
        positions: Vec<usize>,
        value: ScalarValue,
        version: SavedVersion,
    ) -> Self {
        with_tensor!(
            self,
            |input| input
                .fill_positions(layout, positions, value, version)
                .into(),
            meta | _input | unreachable!("dispatched Meta indexed fill above")
        )
    }

    fn scatter_op(&self, dim: isize, index: &Self, source: &Self, op: Write) -> Result<Self> {
        self.check_index_source(source)?;
        index.check_indices(true, true)?;
        let plan = AxisIndex::new(self.shape(), index.shape(), dim)?;
        let region = scalar_as_vector(index.shape());
        let source_shape = scalar_as_vector(source.shape());
        if index.numel() != 0
            && (region.len() != source_shape.len()
                || region
                    .iter()
                    .zip(source_shape)
                    .any(|(&limit, &size)| limit > size))
        {
            return Err(Error::InvalidArgument(
                "index shape exceeds scatter source shape",
            ));
        }
        let source_gradient_matches = region == source_shape;
        if let Self::Meta(_) = self {
            return Ok(self.meta_index_write(index, source, op, source_gradient_matches));
        }
        check_selection_capacity(index.numel(), self.dtype())?;
        let destination = index.with_indices(true, |data| plan.offsets(data))?;
        let source_positions = leading_region_offsets(region, source_shape)?;
        self.write_selection(
            source,
            IndexWrites {
                source: source_positions,
                destination,
                source_backward_error: (!source_gradient_matches).then_some(SCATTER_GRAD_SHAPE),
            },
            op,
            vec![index.saved_version()],
            self.dense_layout(),
        )
    }

    /// Adds whole source slices, scaling them by `alpha` before the addition.
    pub fn index_add(
        &self,
        dim: isize,
        index: &Self,
        source: &Self,
        alpha: ScalarValue,
    ) -> Result<Self> {
        self.write_slices(dim, index, source, Write::Add(alpha))
    }

    /// Replaces whole slices using a scalar or vector of I64 indices.
    pub fn index_copy(&self, dim: isize, index: &Self, source: &Self) -> Result<Self> {
        self.common_device(index, false)?;
        self.write_slices(dim, index, source, Write::Copy)
    }

    fn write_slices(&self, dim: isize, index: &Self, source: &Self, op: Write) -> Result<Self> {
        self.check_index_source(source)?;
        check_vector_indices(index, matches!(op, Write::Add(_)))?;
        let destination = scalar_as_vector(self.shape());
        let source_shape = scalar_as_vector(source.shape());
        let axis = normalize_axis(dim, destination.len())?;
        if destination.len() != source_shape.len()
            || source_shape[axis] != index.numel()
            || destination
                .iter()
                .zip(source_shape)
                .enumerate()
                .any(|(i, (&output, &input))| i != axis && input != output)
        {
            return Err(Error::InvalidArgument(
                "source and destination slice shapes or index count differ",
            ));
        }
        if let Self::Meta(_) = self {
            return Ok(self.meta_index_write(index, source, op, true));
        }
        if let Write::Add(alpha) = op {
            if source.numel() != 0 {
                validate_scalar(alpha, self.dtype())?;
            }
        }
        check_selection_capacity(source.numel(), self.dtype())?;
        let destination = index.with_indices(false, |data| {
            index_select_offsets(self.shape(), dim, data, source.numel(), false)
        })?;
        self.write_selection(
            source,
            IndexWrites {
                source: (0..source.numel()).collect(),
                destination,
                source_backward_error: None,
            },
            op,
            vec![index.saved_version()],
            self.dense_layout(),
        )
    }

    fn check_index_source(&self, source: &Self) -> Result<()> {
        self.common_device(source, false)?;
        if self.dtype() != source.dtype() {
            return Err(Error::InvalidArgument(
                "source and destination dtypes must match",
            ));
        }
        Ok(())
    }

    fn meta_index_write(
        &self,
        index: &Self,
        source: &Self,
        op: Write,
        source_gradient_matches: bool,
    ) -> Self {
        let needs_index = source.requires_grad() || matches!(op, Write::Copy);
        let saved = needs_index
            .then(|| index.saved_version())
            .into_iter()
            .collect();
        let output =
            MetaTensor::operation(self.dense_layout(), self.dtype(), [self, source], saved);
        if source.requires_grad() && !source_gradient_matches {
            output.with_backward_error(SCATTER_GRAD_SHAPE).into()
        } else {
            output.into()
        }
    }

    fn dense_layout(&self) -> Layout {
        Layout::dense(self.shape().to_vec(), self.numel())
    }

    pub(super) fn check_indices(&self, allow_i32: bool, ignore_empty_dtype: bool) -> Result<()> {
        if (ignore_empty_dtype && self.numel() == 0)
            || self.dtype() == DType::I64
            || (allow_i32 && self.dtype() == DType::I32)
        {
            Ok(())
        } else {
            Err(Error::InvalidArgument("invalid index tensor dtype"))
        }
    }

    pub(super) fn with_indices<R>(
        &self,
        ignore_empty_dtype: bool,
        use_indices: impl FnOnce(&[i64]) -> Result<R>,
    ) -> Result<R> {
        if self.numel() == 0 && (ignore_empty_dtype || self.is_meta()) {
            return use_indices(&[]);
        }
        match self {
            Self::I64(index) => use_indices(&index.data()),
            Self::I32(index) => {
                let indices: Vec<_> = index.data().iter().map(|&value| i64::from(value)).collect();
                use_indices(&indices)
            }
            Self::Meta(_) => Err(Error::NoData),
            _ => Err(Error::InvalidArgument("invalid index tensor dtype")),
        }
    }
}

pub(super) fn check_vector_indices(index: &TypedTensor, allow_i32: bool) -> Result<()> {
    if index.shape().len() > 1 {
        return Err(Error::InvalidArgument("expected scalar or vector indices"));
    }
    index.check_indices(allow_i32, false)
}

pub(super) fn signed_sizes(shape: &[usize]) -> Result<Vec<isize>> {
    shape
        .iter()
        .map(|&size| isize::try_from(size).map_err(|_| Error::ShapeOverflow))
        .collect()
}

pub(super) fn check_selection_capacity(count: usize, dtype: DType) -> Result<()> {
    count
        .checked_mul(dtype.item_size().max(std::mem::size_of::<usize>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .map(|_| ())
        .ok_or(Error::ShapeOverflow)
}

pub(super) fn validate_scalar(value: ScalarValue, dtype: DType) -> Result<()> {
    let invalid =
        || Error::InvalidArgument("scalar value cannot be represented by the destination dtype");
    if dtype == DType::Bool {
        return Ok(());
    }
    let (real, imaginary) = match value {
        ScalarValue::Bool(value) => (f64::from(u8::from(value)), 0.0),
        ScalarValue::Integer(value) => (value as f64, 0.0),
        ScalarValue::Float(value) => (value, 0.0),
        ScalarValue::Complex { re, im } => (re, im),
    };
    if !dtype.is_complex() && imaginary != 0.0 {
        return Err(invalid());
    }
    if dtype.is_differentiable() {
        let max = match dtype {
            DType::F16 | DType::C32 => 65_504.0,
            DType::BF16 => f64::from(f32::from_bits(0x7f7f_0000)),
            DType::F32 | DType::C64 => f64::from(f32::MAX),
            _ => f64::MAX,
        };
        if [real, imaginary]
            .into_iter()
            .any(|part| part.is_finite() && part.abs() > max)
        {
            return Err(invalid());
        }
        return Ok(());
    }
    let (lower, upper) = match dtype {
        DType::U8 => (-255, 255),
        DType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        DType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        DType::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => (i64::MIN, i64::MAX),
    };
    let fits = if let ScalarValue::Integer(integer) = value {
        (lower..=upper).contains(&integer)
    } else if dtype == DType::I64 {
        real >= lower as f64 && real < 9_223_372_036_854_775_808.0
    } else {
        (lower as f64..=upper as f64).contains(&real)
    };
    if fits {
        Ok(())
    } else {
        Err(invalid())
    }
}
