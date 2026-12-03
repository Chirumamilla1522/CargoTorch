use super::{
    axis::normalize_axis, broadcast_index, broadcast_shape, broadcast_strides, Edge, Tensor,
};
use crate::{numel, BoolTensor, Error, IndexTensor, Result};

impl Tensor {
    /// Selects values along one axis using a same-rank I64 index tensor.
    /// Repeated indices accumulate into the same position during backward.
    pub fn gather(&self, dim: isize, index: &IndexTensor) -> Result<Self> {
        // PyTorch treats scalar operands as length-one vectors for shape checks.
        let input_shape = if self.shape().is_empty() {
            &[1][..]
        } else {
            self.shape()
        };
        let dim = normalize_axis(dim, input_shape.len())?;
        let mut offsets = Vec::with_capacity(index.data().len());
        if !index.data().is_empty() {
            let index_shape = if index.shape().is_empty() {
                &[1][..]
            } else {
                index.shape()
            };
            if index_shape.len() != input_shape.len() {
                return Err(Error::InvalidArgument(
                    "gather input and index must have the same rank",
                ));
            }
            for (axis, (&index_size, &input_size)) in
                index_shape.iter().zip(input_shape).enumerate()
            {
                if axis != dim && index_size > input_size {
                    return Err(Error::InvalidArgument(
                        "gather index exceeds a non-gather dimension",
                    ));
                }
            }
            if input_shape[dim] == 0 {
                return Err(Error::InvalidArgument("gather index is out of range"));
            }
            let strides = strides(input_shape);
            for (position, &selected) in index.data().iter().enumerate() {
                let selected = usize::try_from(selected)
                    .ok()
                    .filter(|&v| v < input_shape[dim])
                    .ok_or(Error::InvalidArgument("gather index is out of range"))?;
                let mut offset = 0;
                let mut position = position;
                for axis in (0..index_shape.len()).rev() {
                    let size = index_shape[axis];
                    let coordinate = if axis == dim {
                        selected
                    } else {
                        position % size
                    };
                    offset += coordinate * strides[axis];
                    position /= size;
                }
                offsets.push(offset);
            }
        }

        let values: Vec<_> = offsets.iter().map(|&offset| self.data()[offset]).collect();
        let size = self.data().len();
        let edge = Edge::new(self, move |upstream| {
            let mut gradient = vec![0.0; size];
            for (&offset, &value) in offsets.iter().zip(upstream) {
                gradient[offset] += value;
            }
            gradient
        });
        Ok(Self::operation(
            values.into(),
            index.shape().to_vec(),
            vec![edge],
        ))
    }

    /// Replaces selected values after broadcasting the input and mask.
    pub fn masked_fill(&self, mask: &BoolTensor, value: f32) -> Result<Self> {
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let count = numel(&shape)?;
        let mut result = Vec::with_capacity(count);
        let mut input_offsets = self.requires_grad().then(|| Vec::with_capacity(count));
        if count != 0 {
            let input_strides = broadcast_strides(self.shape(), shape.len());
            let mask_strides = broadcast_strides(mask.shape(), shape.len());
            for index in 0..count {
                let mask_offset = broadcast_index(index, &shape, &mask_strides);
                let offset = if mask.data()[mask_offset] {
                    None
                } else {
                    Some(broadcast_index(index, &shape, &input_strides))
                };
                result.push(offset.map_or(value, |offset| self.data()[offset]));
                if let Some(offsets) = &mut input_offsets {
                    offsets.push(offset);
                }
            }
        }
        let mut edges = Vec::new();
        if let Some(offsets) = input_offsets {
            let size = self.data().len();
            edges.push(Edge::new(self, move |upstream| {
                let mut gradient = vec![0.0; size];
                for (offset, &value) in offsets.iter().zip(upstream) {
                    if let Some(offset) = offset {
                        gradient[*offset] += value;
                    }
                }
                gradient
            }));
        }
        Ok(Self::operation(result.into(), shape, edges))
    }

    /// Looks up embedding rows using I64 indices and an optional padding row.
    /// Negative padding indices count from the end of the table.
    pub fn embedding_indices(
        &self,
        indices: &IndexTensor,
        padding_idx: Option<i64>,
    ) -> Result<Self> {
        let &[rows, _] = self.shape() else {
            return Err(Error::InvalidArgument(
                "embedding weights must have rank two",
            ));
        };
        let padding_idx = padding_idx
            .map(|index| {
                if index < 0 {
                    usize::try_from(index.unsigned_abs())
                        .ok()
                        .and_then(|offset| rows.checked_sub(offset))
                } else {
                    usize::try_from(index).ok()
                }
                .ok_or(Error::InvalidArgument(
                    "embedding padding index is out of range",
                ))
            })
            .transpose()?;
        let values = indices
            .data()
            .iter()
            .map(|&index| {
                usize::try_from(index)
                    .map_err(|_| Error::InvalidArgument("embedding index is out of range"))
            })
            .collect::<Result<Vec<_>>>()?;
        self.embedding(&values, indices.shape(), padding_idx)
    }
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; shape.len()];
    let mut stride = 1;
    for (&dim, output) in shape.iter().rev().zip(strides.iter_mut().rev()) {
        *output = stride;
        stride *= dim;
    }
    strides
}
