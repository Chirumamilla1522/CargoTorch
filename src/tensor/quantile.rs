use std::rc::Rc;

use crate::{is_grad_enabled, numel, Error, FloatElement, Result};

use super::{
    axis::AxisLanes,
    layout::{dense_strides, Layout},
    order::compare,
    reduction::{is_nan, ReductionPlan},
    CpuTensor, Edge,
};

/// Interpolation between the two order statistics around a quantile rank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuantileInterpolation {
    #[default]
    Linear,
    Lower,
    Higher,
    Nearest,
    Midpoint,
}

pub(super) struct QuantilePlan {
    lanes: AxisLanes,
    lane_count: usize,
    quantiles: usize,
    pub layout: Layout,
}

impl QuantilePlan {
    pub fn new(
        shape: &[usize],
        quantiles: &[usize],
        dim: Option<isize>,
        keepdim: bool,
    ) -> Result<Self> {
        let len = numel(shape)?;
        if len == 0 {
            return Err(Error::InvalidArgument("quantile requires a nonempty input"));
        }
        if quantiles.len() > 1 {
            return Err(Error::InvalidArgument(
                "quantile probabilities must be scalar or rank one",
            ));
        }
        let lanes = match dim {
            Some(axis) => AxisLanes::new(shape, axis)?,
            None => AxisLanes::new(&[len], 0)?,
        };
        if lanes.width > (1 << 24) {
            return Err(Error::InvalidArgument(
                "quantile reduction axis is too large",
            ));
        }
        let dimensions = dim.as_ref().map(std::slice::from_ref);
        let plan = ReductionPlan::new(shape, dimensions, keepdim, true)?;
        let count = numel(quantiles)?;
        let output_len = plan.len.checked_mul(count).ok_or(Error::ShapeOverflow)?;
        let layout = if quantiles.is_empty() {
            plan.layout()
        } else {
            // Each lane writes its quantiles together, then the quantile axis moves to the front.
            let mut shape = plan.shape;
            shape.push(count);
            let mut strides = dense_strides(&shape);
            shape.rotate_right(1);
            strides.rotate_right(1);
            Layout::strided(shape, strides, 0, output_len)
        };
        Ok(Self {
            lanes,
            lane_count: len / lanes.width,
            quantiles: count,
            layout,
        })
    }
}

#[derive(Clone, Copy)]
struct Sample<T> {
    low_index: usize,
    high_index: usize,
    weight: T,
    rank_grad: T,
    scale: T,
    masked_rank: bool,
}

impl<T: FloatElement> CpuTensor<T> {
    pub(super) fn quantile_reduce(
        &self,
        q: &Self,
        plan: QuantilePlan,
        interpolation: QuantileInterpolation,
        ignore_nan: bool,
    ) -> Result<Self> {
        let probabilities = q.data();
        if probabilities
            .iter()
            .any(|&value| !(T::ZERO..=T::ONE).contains(&value))
        {
            return Err(Error::InvalidArgument(
                "quantile probabilities must be within [0, 1]",
            ));
        }
        plan.layout
            .len
            .checked_mul(std::mem::size_of::<Sample<T>>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::ShapeOverflow)?;

        let input = self.data();
        let mut output = Vec::with_capacity(plan.layout.len);
        let linear = interpolation == QuantileInterpolation::Linear;
        let interpolate = linear || interpolation == QuantileInterpolation::Midpoint;
        let tracked = is_grad_enabled() && (self.requires_grad() || (linear && q.requires_grad()));
        let mut samples = tracked.then(|| Vec::with_capacity(plan.layout.len));
        if plan.quantiles != 0 {
            let mut positions = Vec::with_capacity(plan.lanes.width);
            for lane in plan.lanes.lanes() {
                positions.clear();
                positions.extend(plan.lanes.positions(lane, plan.lanes.width));
                positions.sort_unstable_by(|&left, &right| compare(input[left], input[right]));
                let finite = positions.partition_point(|&position| !is_nan(input[position]));
                let size = if ignore_nan { finite } else { positions.len() };
                let scale = T::from_f64(size as f64 - 1.0);
                for &probability in probabilities.iter() {
                    let rank = probability * scale;
                    let masked = if ignore_nan {
                        rank < T::ZERO
                    } else {
                        finite != positions.len()
                    };
                    let rank = if masked {
                        if ignore_nan {
                            T::ZERO
                        } else {
                            scale
                        }
                    } else {
                        rank
                    };
                    let rank: f64 = rank.into();
                    let (below, above, fraction) = match interpolation {
                        QuantileInterpolation::Linear => (rank.floor(), rank.ceil(), rank.fract()),
                        QuantileInterpolation::Midpoint => (rank.floor(), rank.ceil(), 0.5),
                        QuantileInterpolation::Lower => (rank.floor(), rank.floor(), 0.0),
                        QuantileInterpolation::Higher => (rank.ceil(), rank.ceil(), 0.0),
                        QuantileInterpolation::Nearest => {
                            (rank.round_ties_even(), rank.round_ties_even(), 0.0)
                        }
                    };
                    let low_index = positions[below as usize];
                    let high_index = positions[above as usize];
                    let low = input[low_index];
                    let high = input[high_index];
                    let weight = T::from_f64(fraction);
                    let difference = high - low;
                    let value = match interpolation {
                        QuantileInterpolation::Linear | QuantileInterpolation::Midpoint => {
                            if fraction < 0.5 {
                                low + weight * difference
                            } else {
                                high - (T::ONE - weight) * difference
                            }
                        }
                        _ => low,
                    };
                    output.push(value);
                    if let Some(samples) = &mut samples {
                        samples.push(Sample {
                            low_index,
                            high_index,
                            weight,
                            rank_grad: difference,
                            scale,
                            masked_rank: masked,
                        });
                    }
                }
            }
        }

        let Some(samples) = samples else {
            return Ok(Self::operation_with_layout(
                output.into(),
                plan.layout,
                Vec::new(),
            ));
        };
        let samples: Rc<[_]> = samples.into();
        let lane_count = plan.lane_count;
        let count = plan.quantiles;
        let size = self.numel();
        let selected = samples.clone();
        let values_edge = Edge::new(self, move |gradient| {
            let mut result = vec![T::ZERO; size];
            for (i, sample) in selected.iter().enumerate() {
                let grad = gradient[(i % count) * lane_count + i / count];
                if interpolate {
                    result[sample.low_index] += grad * (T::ONE - sample.weight);
                    result[sample.high_index] += grad * sample.weight;
                } else {
                    result[sample.low_index] += grad;
                }
            }
            result
        });
        let mut edges = vec![values_edge];
        if linear {
            let scale = plan.lanes.width - 1;
            edges.push(Edge::new(q, move |gradient| {
                let mut result = vec![T::ZERO; count];
                for (i, sample) in samples.iter().enumerate() {
                    if !sample.masked_rank {
                        let q_index = i % count;
                        let upstream = gradient[q_index * lane_count + i / count];
                        let contribution = upstream * sample.rank_grad;
                        result[q_index] += if ignore_nan {
                            contribution * sample.scale
                        } else {
                            contribution
                        };
                    }
                }
                if !ignore_nan {
                    let count = T::from_f64(scale as f64);
                    for gradient in &mut result {
                        *gradient = *gradient * count;
                    }
                }
                result
            }));
        }
        Ok(Self::operation_with_layout(
            output.into(),
            plan.layout,
            edges,
        ))
    }
}
