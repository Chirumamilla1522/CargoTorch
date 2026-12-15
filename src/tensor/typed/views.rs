use crate::{Error, Result};

use super::super::{
    axis::{movedim_axes, normalize_axis},
    concatenate::{cat_layout, stack_shape, unbind_views, Split},
    MetaTensor,
};
use super::TypedTensor;

impl TypedTensor {
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Ok(
            with_tensor!(self, |input| input.reshape(shape).map(Self::from))?
                .reshape_gradient(self),
        )
    }

    pub fn view(&self, shape: &[isize]) -> Result<Self> {
        with_tensor!(self, |input| input.view(shape).map(Self::from))
    }

    pub fn reshape_inferred(&self, shape: &[isize]) -> Result<Self> {
        Ok(
            with_tensor!(self, |input| input.reshape_inferred(shape).map(Self::from))?
                .reshape_gradient(self),
        )
    }

    pub fn as_strided(
        &self,
        shape: &[usize],
        strides: &[usize],
        offset: Option<usize>,
    ) -> Result<Self> {
        with_tensor!(self, |input| input
            .as_strided(shape, strides, offset)
            .map(Self::from))
    }

    pub fn expand(&self, shape: &[isize]) -> Result<Self> {
        let expanded = with_tensor!(self, |input| input.expand(shape).map(Self::from))?;
        let input_shape = self.shape().to_vec();
        Ok(expanded.unary_gradient(self, move |g| g.sum_to_size(&input_shape)))
    }

    pub fn permute(&self, dims: &[isize]) -> Result<Self> {
        with_tensor!(self, |input| input.permute(dims).map(Self::from))
    }

    pub fn transpose(&self, first: isize, second: isize) -> Result<Self> {
        let output = with_tensor!(self, |input| input.transpose(first, second).map(Self::from))?;
        Ok(output.unary_gradient(self, move |g| g.transpose(first, second)))
    }

    /// Moves the given source axes to their destination positions simultaneously.
    pub fn movedim(&self, source: &[isize], destination: &[isize]) -> Result<Self> {
        self.permute(&movedim_axes(source, destination, self.shape().len())?)
    }

    /// Transposes a tensor of rank at most two, as in `torch.t`.
    pub fn t(&self) -> Result<Self> {
        let rank = self.shape().len();
        if rank > 2 {
            return Err(Error::InvalidArgument("t expects at most two dimensions"));
        }
        self.transpose(0, isize::from(rank == 2))
    }

    /// Transposes the last two axes of a matrix or batch of matrices.
    pub fn matrix_transpose(&self) -> Result<Self> {
        match self.shape().len() {
            0 => Ok(self.clone()),
            1 => Err(Error::InvalidArgument("matrix transpose requires a matrix")),
            _ => self.transpose(-2, -1),
        }
    }

    /// Returns the conjugate transpose of a matrix or batch of matrices.
    pub fn adjoint(&self) -> Result<Self> {
        Ok(self.matrix_transpose()?.conj())
    }

    pub fn alias(&self) -> Self {
        with_tensor!(
            self,
            |input| Self::from(input.alias()),
            meta | input | Self::from(input.alias_tensor())
        )
    }

    /// Slices an axis with Python-style bounds and a positive step.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        let output = with_tensor!(self, |input| input
            .slice(dim, start, end, step)
            .map(Self::from))?;
        output.slice_gradient(self, dim, start, end, step)
    }

    pub fn narrow(&self, dim: isize, start: isize, length: usize) -> Result<Self> {
        with_tensor!(self, |input| input
            .narrow(dim, start, length)
            .map(Self::from))
    }

    pub fn select(&self, dim: isize, index: isize) -> Result<Self> {
        with_tensor!(self, |input| input.select(dim, index).map(Self::from))
    }

    pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
        with_tensor!(self, |input| input.unsqueeze(dim).map(Self::from))
    }

    pub fn squeeze(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.squeeze()))
    }

    pub fn squeeze_dim(&self, dim: isize) -> Result<Self> {
        with_tensor!(self, |input| input.squeeze_dim(dim).map(Self::from))
    }

    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        with_tensor!(self, |input| input.squeeze_dims(dims).map(Self::from))
    }

    pub fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self> {
        with_tensor!(self, |input| input
            .flatten(start_dim, end_dim)
            .map(Self::from))
    }

    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        with_tensor!(self, |input| input
            .diagonal(offset, dim1, dim2)
            .map(Self::from))
    }

    pub fn unfold(&self, dim: isize, size: usize, step: usize) -> Result<Self> {
        with_tensor!(self, |input| input.unfold(dim, size, step).map(Self::from))
    }

    /// Joins tensors on the same device along an existing axis, promoting their dtypes.
    pub fn cat(tensors: &[Self], dim: isize) -> Result<Self> {
        let first = tensors
            .first()
            .ok_or(Error::InvalidArgument("cat requires a tensor list"))?;
        let mut dtype = first.dtype();
        for tensor in &tensors[1..] {
            first.common_device(tensor, false)?;
            dtype = dtype.promote(tensor.dtype());
        }
        let (axis, layout) = cat_layout(tensors.iter().map(Self::layout), dim, first.device())?;
        if first.is_meta() {
            Ok(MetaTensor::cat(tensors, layout, dtype).into())
        } else {
            Self::cat_cpu(tensors, axis, layout, dtype)
        }
    }

    /// Joins equally shaped tensors on the same device along a new axis.
    pub fn stack(tensors: &[Self], dim: isize) -> Result<Self> {
        let (axis, shape) = stack_shape(tensors.iter().map(Self::shape), dim)?;
        if axis + 1 < shape.len() {
            return Self::cat(tensors, dim)?.reshape(&shape);
        }
        let expanded = tensors
            .iter()
            .map(|tensor| tensor.unsqueeze(dim))
            .collect::<Result<Vec<_>>>()?;
        Self::cat(&expanded, dim)
    }

    pub fn atleast_1d(&self) -> Result<Self> {
        if self.shape().is_empty() {
            self.reshape(&[1])
        } else {
            Ok(self.clone())
        }
    }

    pub fn atleast_2d(&self) -> Result<Self> {
        match self.shape().len() {
            0 => self.reshape(&[1, 1]),
            1 => self.unsqueeze(0),
            _ => Ok(self.clone()),
        }
    }

    pub fn atleast_3d(&self) -> Result<Self> {
        match self.shape().len() {
            0 => self.reshape(&[1, 1, 1]),
            1 => self.unsqueeze(0)?.unsqueeze(-1),
            2 => self.unsqueeze(-1),
            _ => Ok(self.clone()),
        }
    }

    pub fn hstack(tensors: &[Self]) -> Result<Self> {
        let dim = tensors
            .first()
            .map_or(0, |input| isize::from(input.shape().len() > 1));
        Self::cat_transformed(tensors, dim, Self::atleast_1d)
    }

    pub fn vstack(tensors: &[Self]) -> Result<Self> {
        Self::cat_transformed(tensors, 0, Self::atleast_2d)
    }

    pub fn dstack(tensors: &[Self]) -> Result<Self> {
        Self::cat_transformed(tensors, 2, Self::atleast_3d)
    }

    pub fn column_stack(tensors: &[Self]) -> Result<Self> {
        Self::cat_transformed(tensors, 1, |input| {
            if input.shape().len() <= 1 {
                input.reshape(&[input.numel(), 1])
            } else {
                Ok(input.clone())
            }
        })
    }

    fn cat_transformed(
        tensors: &[Self],
        dim: isize,
        transform: impl FnMut(&Self) -> Result<Self>,
    ) -> Result<Self> {
        let inputs = tensors.iter().map(transform).collect::<Result<Vec<_>>>()?;
        Self::cat(&inputs, dim)
    }

    /// Splits into storage-sharing pieces of at most the given size along an axis.
    pub fn split(&self, size: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Size(size), dim)
    }

    pub fn split_with_sizes(&self, sizes: &[usize], dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Sizes(sizes), dim)
    }

    pub fn chunk(&self, chunks: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Chunks(chunks), dim)
    }

    /// Returns exactly `sections` pieces, distributing the extra elements to the first pieces.
    pub fn tensor_split(&self, sections: usize, dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Sections(sections), dim)
    }

    /// Splits at slice endpoints, including negative, repeated, or out-of-order indices.
    pub fn tensor_split_at(&self, indices: &[isize], dim: isize) -> Result<Vec<Self>> {
        self.split_views(Split::Indices(indices), dim)
    }

    /// Splits using either a scalar count or a vector of endpoints on a CPU I64 tensor.
    pub fn tensor_split_by(&self, indices: &Self, dim: isize) -> Result<Vec<Self>> {
        let Self::I64(indices) = indices else {
            return Err(Error::InvalidArgument(
                "split indices must be a CPU I64 tensor",
            ));
        };
        match indices.shape() {
            [] => {
                let sections = usize::try_from(indices.data()[0])
                    .map_err(|_| Error::InvalidArgument("sections must be positive"))?;
                self.tensor_split(sections, dim)
            }
            [_] => {
                let indices = indices
                    .data()
                    .iter()
                    .copied()
                    .map(isize::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|_| Error::InvalidArgument("split index is out of range"))?;
                self.tensor_split_at(&indices, dim)
            }
            _ => Err(Error::InvalidArgument(
                "split indices must be scalar or rank one",
            )),
        }
    }

    pub fn hsplit(&self, sections: usize) -> Result<Vec<Self>> {
        let dim = isize::from(self.shape().len() > 1);
        self.split_even(sections, dim)
    }

    pub fn hsplit_at(&self, indices: &[isize]) -> Result<Vec<Self>> {
        let dim = isize::from(self.shape().len() > 1);
        self.tensor_split_at(indices, dim)
    }

    pub fn vsplit(&self, sections: usize) -> Result<Vec<Self>> {
        self.check_vsplit()?;
        self.split_even(sections, 0)
    }

    pub fn vsplit_at(&self, indices: &[isize]) -> Result<Vec<Self>> {
        self.check_vsplit()?;
        self.tensor_split_at(indices, 0)
    }

    fn check_vsplit(&self) -> Result<()> {
        if self.shape().len() < 2 {
            return Err(Error::InvalidArgument(
                "vsplit requires at least two dimensions",
            ));
        }
        Ok(())
    }

    pub fn dsplit(&self, sections: usize) -> Result<Vec<Self>> {
        self.split_even(sections, 2)
    }

    pub fn dsplit_at(&self, indices: &[isize]) -> Result<Vec<Self>> {
        self.tensor_split_at(indices, 2)
    }

    fn split_even(&self, sections: usize, dim: isize) -> Result<Vec<Self>> {
        let axis = normalize_axis(dim, self.shape().len())?;
        if self.shape()[axis].checked_rem(sections) != Some(0) {
            return Err(Error::InvalidArgument(
                "axis size must be divisible by the number of sections",
            ));
        }
        self.tensor_split(sections, dim)
    }

    fn split_views(&self, split: Split<'_>, dim: isize) -> Result<Vec<Self>> {
        split.views(self.shape(), dim, |axis, start, end| {
            with_tensor!(self, |input| input
                .slice_axis(axis, start, end, 1)
                .map(Self::from))
        })
    }

    pub fn unbind(&self, dim: isize) -> Result<Vec<Self>> {
        unbind_views(self.shape(), dim, |axis, index| {
            with_tensor!(self, |input| input.select_axis(axis, index).map(Self::from))
        })
    }
}
