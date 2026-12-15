use std::rc::Rc;

use crate::{numel, Complex32, Complex64, DType, Error, Result, ScalarValue, TensorElement};

use super::{
    axis::{normalize_axis, AxisLanes},
    layout::{dense_strides, Layout},
    CpuTensor, Edge, SavedVersion,
};

/// A coordinate map from indices on one axis to logical row-major offsets.
pub(super) struct AxisIndex<'a> {
    input_shape: &'a [usize],
    index_shape: &'a [usize],
    axis: usize,
}

impl<'a> AxisIndex<'a> {
    pub fn new(input_shape: &'a [usize], index_shape: &'a [usize], dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, input_shape.len().max(1))?;
        let input_shape = scalar_as_vector(input_shape);
        let index_shape = scalar_as_vector(index_shape);
        if !index_shape.contains(&0) {
            if input_shape.len() != index_shape.len() {
                return Err(Error::InvalidArgument(
                    "input and index must have the same rank",
                ));
            }
            if input_shape
                .iter()
                .zip(index_shape)
                .enumerate()
                .any(|(i, (&input, &index))| i != axis && index > input)
            {
                return Err(Error::InvalidArgument(
                    "index exceeds a dimension outside the indexed axis",
                ));
            }
        }
        Ok(Self {
            input_shape,
            index_shape,
            axis,
        })
    }

    pub fn offsets(&self, indices: &[i64]) -> Result<Vec<usize>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        let strides = dense_strides(self.input_shape);
        indices
            .iter()
            .enumerate()
            .map(|(mut position, &selected)| {
                let selected = checked_index(selected, self.input_shape[self.axis], false)?;
                let mut offset = 0;
                for (axis, (&size, &stride)) in
                    self.index_shape.iter().zip(&strides).enumerate().rev()
                {
                    let coordinate = if axis == self.axis {
                        selected
                    } else {
                        position % size
                    };
                    offset += coordinate * stride;
                    position /= size;
                }
                Ok(offset)
            })
            .collect()
    }
}

pub(super) fn checked_index(value: i64, length: usize, wrap_negative: bool) -> Result<usize> {
    let position = if wrap_negative && value < 0 {
        usize::try_from(value.unsigned_abs())
            .ok()
            .and_then(|distance| length.checked_sub(distance))
    } else {
        usize::try_from(value).ok()
    };
    position
        .filter(|&position| position < length)
        .ok_or(Error::InvalidArgument("index is out of range"))
}

pub(super) fn scalar_as_vector(shape: &[usize]) -> &[usize] {
    if shape.is_empty() {
        &[1]
    } else {
        shape
    }
}

pub(super) fn index_select_offsets(
    input_shape: &[usize],
    dim: isize,
    indices: &[i64],
    output_len: usize,
    wrap_negative: bool,
) -> Result<Vec<usize>> {
    let lanes = AxisLanes::new(input_shape, dim)?;
    let selected = indices
        .iter()
        .map(|&index| checked_index(index, lanes.width, wrap_negative))
        .collect::<Result<Vec<_>>>()?;
    let mut offsets = vec![0; output_len];
    for lane in lanes.lanes() {
        let source = lanes.positions(lane, lanes.width);
        for (position, &index) in lanes.positions(lane, selected.len()).zip(&selected) {
            offsets[position] = source.clone().nth(index).expect("validated axis index");
        }
    }
    Ok(offsets)
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn read_positions(
        &self,
        shape: Vec<usize>,
        positions: Vec<usize>,
        saved: Vec<SavedVersion>,
        backward_error: Option<&'static str>,
    ) -> Self {
        let output = Layout::dense(shape, positions.len());
        let backward =
            backward_error.map_or(IndexReadBackward::Widened, IndexReadBackward::Unsupported);
        self.read_positions_in_layout(output, positions, saved, backward)
    }

    pub(super) fn read_positions_in_layout(
        &self,
        layout: Layout,
        positions: Vec<usize>,
        saved: Vec<SavedVersion>,
        backward: IndexReadBackward,
    ) -> Self {
        let values = if positions.is_empty() {
            Rc::from([])
        } else {
            let input = self.data();
            if layout.contiguous {
                positions.iter().map(|&position| input[position]).collect()
            } else {
                let mut values = vec![T::ZERO; layout.len];
                for (output, &position) in positions.iter().enumerate() {
                    values[layout.position(output)] = input[position];
                }
                values.into()
            }
        };
        let size = self.numel();
        let mut edge = match backward {
            IndexReadBackward::Unsupported(message) => Edge::unsupported(self, message),
            IndexReadBackward::InDType => Edge::new(self, move |gradient| {
                let mut result = vec![T::ZERO; size];
                for (&position, &value) in positions.iter().zip(gradient) {
                    result[position] = result[position].accumulate(value);
                }
                result
            }),
            IndexReadBackward::Widened => Edge::new(self, move |gradient| {
                let mut result = vec![T::OpMath::ZERO; size];
                for (&position, &value) in positions.iter().zip(gradient) {
                    result[position] = result[position].accumulate(value.to_opmath());
                }
                result.into_iter().map(T::from_opmath).collect()
            }),
        };
        for version in saved {
            edge.save_version(version);
        }
        Self::operation_with_layout(values, layout, vec![edge])
    }

    pub(super) fn write_positions(
        &self,
        source: &Self,
        writes: IndexWrites,
        operation: Write,
        saved: Vec<SavedVersion>,
        output: Layout,
    ) -> Self {
        let writes = Rc::new(writes);
        let src = source.data();
        let dst = self.data();
        let values: Vec<T> = match operation {
            Write::Copy => {
                let mut values = dst.to_vec();
                for (&to, &from) in writes.destination.iter().zip(&writes.source) {
                    values[to] = src[from];
                }
                values
            }
            Write::Accumulate => {
                let mut values = dst.to_vec();
                for (&to, &from) in writes.destination.iter().zip(&writes.source) {
                    values[to] = values[to].accumulate(src[from]);
                }
                values
            }
            Write::Add(alpha) => {
                let mut values: Vec<_> = dst.iter().map(|&value| value.to_opmath()).collect();
                for (&to, &from) in writes.destination.iter().zip(&writes.source) {
                    values[to] = values[to].accumulate(scale(src[from], alpha));
                }
                values.into_iter().map(T::from_opmath).collect()
            }
        };
        let values = if output.contiguous {
            values
        } else {
            let mut physical = vec![T::ZERO; output.len];
            for (index, value) in values.into_iter().enumerate() {
                physical[output.position(index)] = value;
            }
            physical
        };
        let destinations = writes.clone();
        let mut input_edge = Edge::new(self, move |gradient| {
            if matches!(operation, Write::Copy) {
                overwritten_gradient(gradient, &destinations.destination)
            } else {
                gradient.to_vec()
            }
        });
        if !matches!(operation, Write::Add(_)) {
            for version in &saved {
                input_edge.save_version(version.clone());
            }
        }
        let source_len = source.numel();
        let mut source_edge = if let Some(message) = writes.source_backward_error {
            Edge::unsupported(source, message)
        } else {
            Edge::new(source, move |gradient| {
                let mut result = vec![T::ZERO; source_len];
                for (&to, &from) in writes.destination.iter().zip(&writes.source) {
                    result[from] = match operation {
                        Write::Copy | Write::Accumulate => gradient[to],
                        Write::Add(alpha) => T::from_opmath(scale(gradient[to], alpha)),
                    };
                }
                result
            })
        };
        for version in saved {
            source_edge.save_version(version);
        }
        Self::operation_with_layout(values.into(), output, vec![input_edge, source_edge])
    }

    pub(super) fn write_indexed_(
        &self,
        source: &Self,
        positions: &[usize],
        accumulate: bool,
    ) -> Result<()> {
        self.check_grad_for_write(source.requires_grad())?;
        if positions.is_empty() {
            return self.0.storage.bump_version();
        }
        let values = source.data();
        let layout = &self.0.layout;
        self.0.storage.write(|storage| {
            for (&position, &value) in positions.iter().zip(values.iter()) {
                let slot = &mut storage[layout.position(position)];
                let value = if accumulate {
                    layout.logical_value(*slot).accumulate(value)
                } else {
                    value
                };
                *slot = layout.logical_value(value);
            }
        })
    }

    pub(super) fn fill_positions(
        &self,
        layout: Layout,
        positions: Vec<usize>,
        value: ScalarValue,
        index_version: SavedVersion,
    ) -> Self {
        let input = self.data();
        let mut values = if layout.contiguous {
            input.to_vec()
        } else {
            let mut values = vec![T::ZERO; layout.len];
            for (position, &value) in input.iter().enumerate() {
                values[layout.position(position)] = value;
            }
            values
        };
        let value = T::from_scalar(value);
        for &position in &positions {
            values[layout.position(position)] = value;
        }
        let edge = Edge::new(self, move |gradient| {
            overwritten_gradient(gradient, &positions)
        })
        .saving_versions(&[&index_version]);
        Self::operation_with_layout(values.into(), layout, vec![edge])
    }
}

fn overwritten_gradient<T: TensorElement>(gradient: &[T], positions: &[usize]) -> Vec<T> {
    let mut result = gradient.to_vec();
    for &position in positions {
        result[position] = T::ZERO;
    }
    result
}

#[derive(Clone, Copy)]
pub(super) enum Write {
    Copy,
    Add(ScalarValue),
    Accumulate,
}

pub(super) enum IndexReadBackward {
    Widened,
    InDType,
    Unsupported(&'static str),
}

pub(super) struct IndexWrites {
    pub source: Vec<usize>,
    pub destination: Vec<usize>,
    pub source_backward_error: Option<&'static str>,
}

pub(super) const SCATTER_GRAD_SHAPE: &str =
    "scatter source gradient requires matching source and index shapes";

fn scale<T: TensorElement>(value: T, alpha: ScalarValue) -> T::OpMath {
    if matches!(alpha, ScalarValue::Integer(1)) {
        return value.to_opmath();
    }
    let alpha = T::from_scalar(alpha).to_scalar();
    let value = value.to_scalar();
    let product = match T::OpMath::DTYPE {
        DType::C64 => (Complex32::from_scalar(value) * Complex32::from_scalar(alpha)).to_scalar(),
        DType::C128 => (Complex64::from_scalar(value) * Complex64::from_scalar(alpha)).to_scalar(),
        DType::F32 | DType::F64 => {
            ScalarValue::Float(f64::from_scalar(value) * f64::from_scalar(alpha))
        }
        _ => ScalarValue::Integer(value.integer().wrapping_mul(alpha.integer())),
    };
    T::OpMath::from_scalar(product)
}

/// Maps the first elements of each multidimensional source axis to its row-major buffer.
pub(super) fn leading_region_offsets(region: &[usize], source: &[usize]) -> Result<Vec<usize>> {
    let len = numel(region)?;
    let strides = dense_strides(source);
    Ok((0..len)
        .map(|position| super::broadcast_index(position, region, &strides))
        .collect())
}
