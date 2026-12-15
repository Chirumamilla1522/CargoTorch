use super::{broadcast_shape, layout::Layout, mask::Mask, CpuTensor, SavedVersion, Tensor};
use crate::{numel, BoolTensor, Error, IndexTensor, Result};

impl Tensor {
    /// Selects values along one axis using a same-rank I64 index tensor.
    /// Repeated indices accumulate into the same position during backward.
    pub fn gather(&self, dim: isize, index: &IndexTensor) -> Result<Self> {
        let plan = super::selection::AxisIndex::new(self.shape(), index.shape(), dim)?;
        let positions = plan.offsets(index.data())?;
        Ok(self.read_positions(
            index.shape().to_vec(),
            positions,
            vec![SavedVersion::new(&self.0.storage)],
            None,
        ))
    }

    /// Replaces selected values after broadcasting the input and mask.
    pub fn masked_fill(&self, mask: &BoolTensor, value: f32) -> Result<Self> {
        let shape = broadcast_shape(self.shape(), mask.shape())?;
        let count = numel(&shape)?;
        Ok(CpuTensor::choose(
            &Self::scalar(value, false),
            self,
            Layout::dense(shape, count),
            Mask::new(mask.shape(), mask.data()),
            None,
        ))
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
