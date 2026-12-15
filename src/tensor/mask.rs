use crate::{is_grad_enabled, numel, Error, Result, TensorElement};

use super::{broadcast_index, broadcast_strides, layout::Layout, CpuTensor, Edge, SavedVersion};

pub(super) struct Mask<'a> {
    shape: &'a [usize],
    values: &'a [bool],
}

impl<'a> Mask<'a> {
    pub fn new(shape: &'a [usize], values: &'a [bool]) -> Self {
        Self { shape, values }
    }

    fn broadcast<'b>(&'b self, layout: &'b Layout) -> impl Iterator<Item = bool> + 'b {
        let strides = offsets_for(self.shape, layout);
        (0..layout.len)
            .map(move |index| self.values[broadcast_index(index, &layout.shape, &strides)])
    }

    pub fn positions(&self, layout: &Layout) -> Vec<usize> {
        self.broadcast(layout)
            .enumerate()
            .filter_map(|(index, selected)| selected.then_some(index))
            .collect()
    }
}

fn offsets_for(shape: &[usize], output: &Layout) -> Vec<usize> {
    if output.len == 0 {
        Vec::new()
    } else {
        broadcast_strides(shape, output.shape.len())
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn choose(
        left: &Self,
        right: &Self,
        layout: Layout,
        mask: Mask<'_>,
        version: Option<SavedVersion>,
    ) -> Self {
        let (left_data, right_data) = (left.data(), right.data());
        let left_strides = offsets_for(left.shape(), &layout);
        let right_strides = offsets_for(right.shape(), &layout);
        let mut values = vec![T::ZERO; layout.len];
        let mut left_positions = (is_grad_enabled() && left.requires_grad()).then(Vec::new);
        let mut right_positions = (is_grad_enabled() && right.requires_grad()).then(Vec::new);
        for (index, selected) in mask.broadcast(&layout).enumerate() {
            let (data, strides, positions) = if selected {
                (&left_data, &left_strides, &mut left_positions)
            } else {
                (&right_data, &right_strides, &mut right_positions)
            };
            let offset = broadcast_index(index, &layout.shape, strides);
            values[layout.position(index)] = data[offset];
            if let Some(positions) = positions {
                positions.push((index, offset));
            }
        }
        let edges = [(left, left_positions), (right, right_positions)]
            .into_iter()
            .filter_map(|(parent, positions)| {
                let positions = positions?;
                let len = parent.numel();
                let mut edge = Edge::new(parent, move |gradient: &[T]| {
                    let mut result = vec![T::OpMath::ZERO; len];
                    for &(output, input) in &positions {
                        result[input] = result[input].accumulate(gradient[output].to_opmath());
                    }
                    result.into_iter().map(T::from_opmath).collect()
                });
                if let Some(version) = &version {
                    edge.save_version(version.clone());
                }
                Some(edge)
            })
            .collect();
        Self::operation_with_layout(values.into(), layout, edges)
    }

    pub(super) fn fill_mask_(
        &self,
        mask: Mask<'_>,
        value: T,
        source_requires_grad: bool,
    ) -> Result<()> {
        self.check_grad_for_write(source_requires_grad)?;
        let mut selected = mask.broadcast(&self.0.layout);
        self.update_values(|old, _| {
            if selected.next().expect("one mask decision per element") {
                value
            } else {
                old
            }
        })
    }

    pub(super) fn scatter_mask_(&self, source: &Self, positions: Vec<usize>) -> Result<()> {
        self.check_grad_for_write(source.requires_grad())?;
        self.check_write_layout()?;
        let data = source.data();
        let mut writes = positions.into_iter().zip(data.iter()).peekable();
        self.update_values(
            |old, index| match writes.next_if(|&(position, _)| position == index) {
                Some((_, &value)) => value,
                None => old,
            },
        )
    }

    pub(super) fn nonzero_coordinates(
        &self,
        fixed: Option<(usize, i64)>,
    ) -> Result<CpuTensor<i64>> {
        let rank = self.shape().len();
        let input = self.data();
        let offsets = input
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value != T::ZERO).then_some(index));
        let (rows, fill, contiguous) = match fixed {
            Some((rows, fill)) => (rows, fill, true),
            None => (offsets.clone().count(), 0, false),
        };
        let shape = vec![rows, rank];
        let len = numel(&shape)?;
        let layout = if contiguous {
            Layout::dense(shape, len)
        } else {
            Layout::strided(shape, vec![1, rows], 0, len)
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(len)
            .map_err(|_| Error::InvalidArgument("cannot allocate nonzero coordinates"))?;
        output.resize(len, fill);
        if rank != 0 {
            for (row, mut index) in offsets.take(rows).enumerate() {
                for (axis, &size) in self.shape().iter().enumerate().rev() {
                    output[layout.position(row * rank + axis)] = (index % size) as i64;
                    index /= size;
                }
            }
        }
        Ok(CpuTensor::operation_with_layout(
            output.into(),
            layout,
            Vec::new(),
        ))
    }
}
