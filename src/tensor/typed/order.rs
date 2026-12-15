use crate::{numel, DType, Error, Result};

use super::super::{
    axis::AxisLanes, layout::Layout, order::OrderOp, reduction::ReductionPlan, MetaTensor,
};
use super::TypedTensor;

impl TypedTensor {
    /// Sorts along an axis and returns values and I64 indices.
    pub fn sort(&self, dim: isize, descending: bool, stable: bool) -> Result<(Self, Self)> {
        let layout = self.layout().preserved_dense();
        if let Self::Meta(input) = self {
            return Ok(self.meta_order(input, layout, false));
        }
        let lanes = AxisLanes::new(self.shape(), dim)?;
        self.require_ordered_dtype(true)?;
        self.cpu_order(
            lanes,
            layout,
            lanes.width,
            OrderOp::Sort { descending, stable },
        )
    }

    /// Returns the I64 permutation that sorts each axis lane.
    pub fn argsort(&self, dim: isize, descending: bool, stable: bool) -> Result<Self> {
        self.sort(dim, descending, stable)
            .map(|(_, indices)| indices)
    }

    pub fn msort(&self) -> Result<Self> {
        self.sort(0, false, false).map(|(values, _)| values)
    }

    /// Selects the largest or smallest `k` elements along an axis, with their indices.
    pub fn topk(&self, k: usize, dim: isize, largest: bool, sorted: bool) -> Result<(Self, Self)> {
        let lanes = AxisLanes::new(self.shape(), dim)?;
        if k > lanes.width {
            return Err(Error::InvalidArgument(
                "topk requires k no greater than the axis size",
            ));
        }
        let mut shape = self.shape().to_vec();
        if let Some(width) = shape.get_mut(lanes.axis) {
            *width = k;
        }
        let len = numel(&shape)?;
        let layout = Layout::dense(shape, len);
        if let Self::Meta(input) = self {
            return Ok(self.meta_order(input, layout, false));
        }
        self.require_ordered_dtype(false)?;
        let output_width = if self.shape().is_empty() { 1 } else { k };
        self.cpu_order(
            lanes,
            layout,
            output_width,
            OrderOp::TopK {
                count: k,
                largest,
                sorted,
            },
        )
    }

    /// Selects the one-based kth smallest value and its index along an axis.
    pub fn kthvalue(&self, k: usize, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        let lanes = AxisLanes::new(self.shape(), dim)?;
        if k == 0 || k > lanes.width {
            return Err(Error::InvalidArgument(
                "kthvalue requires k in 1..=axis size",
            ));
        }
        self.order_reduce(lanes, dim, keepdim, OrderOp::Kth { rank: k })
    }

    pub fn median(&self) -> Result<Self> {
        self.median_all(false)
    }

    pub fn nanmedian(&self) -> Result<Self> {
        self.median_all(true)
    }

    fn median_all(&self, ignore_nan: bool) -> Result<Self> {
        let layout = Layout::dense(Vec::new(), 1);
        if let Self::Meta(input) = self {
            return Ok(input
                .reduction(layout, self.dtype(), vec![self.saved_version()], true)
                .into());
        }
        if self.numel() != 0 {
            self.require_ordered_dtype(false)?;
        }
        Ok(with_tensor!(
            self,
            |input| Self::from(input.median_all(ignore_nan)),
            meta | _input | unreachable!("dispatched Meta median above")
        ))
    }

    pub fn median_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.median_axis(dim, keepdim, false)
    }

    pub fn nanmedian_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.median_axis(dim, keepdim, true)
    }

    fn median_axis(&self, dim: isize, keepdim: bool, ignore_nan: bool) -> Result<(Self, Self)> {
        let lanes = AxisLanes::new(self.shape(), dim)?;
        self.order_reduce(lanes, dim, keepdim, OrderOp::Median { ignore_nan })
    }

    fn order_reduce(
        &self,
        lanes: AxisLanes,
        dim: isize,
        keepdim: bool,
        op: OrderOp,
    ) -> Result<(Self, Self)> {
        let plan = ReductionPlan::new(self.shape(), Some(&[dim]), keepdim, true)?;
        let layout = plan.layout();
        if let Self::Meta(input) = self {
            return Ok(self.meta_order(input, layout, false));
        }
        plan.require_nonempty_lanes()?;
        if !(self.shape().is_empty() && matches!(op, OrderOp::Kth { .. })) {
            self.require_ordered_dtype(false)?;
        }
        self.cpu_order(lanes, layout, 1, op)
    }

    /// Computes each prefix maximum and returns the last matching index.
    pub fn cummax(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, true)
    }

    /// Computes each prefix minimum and returns the last matching index.
    pub fn cummin(&self, dim: isize) -> Result<(Self, Self)> {
        self.cumulative_extreme(dim, false)
    }

    fn cumulative_extreme(&self, dim: isize, largest: bool) -> Result<(Self, Self)> {
        let layout = Layout::dense(self.shape().to_vec(), self.numel());
        let dim = if self.numel() == 0 { 0 } else { dim };
        let lanes = AxisLanes::new(self.shape(), dim)?;
        if let Self::Meta(input) = self {
            return Ok(self.meta_order(input, layout, true));
        }
        if !self.shape().is_empty() && self.numel() != 0 {
            self.require_ordered_dtype(true)?;
        }
        self.cpu_order(lanes, layout, lanes.width, OrderOp::Cumulative { largest })
    }

    fn require_ordered_dtype(&self, allow_bool: bool) -> Result<()> {
        if self.dtype().is_complex() || (!allow_bool && self.dtype() == DType::Bool) {
            return Err(Error::InvalidArgument(
                "order statistic is unsupported for this CPU dtype",
            ));
        }
        Ok(())
    }

    fn cpu_order(
        &self,
        lanes: AxisLanes,
        layout: Layout,
        width: usize,
        op: OrderOp,
    ) -> Result<(Self, Self)> {
        layout
            .len
            .checked_mul(self.dtype().item_size().max(8))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(Error::ShapeOverflow)?;
        Ok(with_tensor!(
            self,
            |input| {
                let (values, indices) = input.order_along_axis(lanes, layout, width, op);
                (values.into(), indices.into())
            },
            meta | _input | unreachable!("dispatched Meta order statistic above")
        ))
    }

    fn meta_order(&self, input: &MetaTensor, layout: Layout, save_input: bool) -> (Self, Self) {
        let indices: Self = MetaTensor::leaf(layout.clone(), DType::I64, false).into();
        let mut saved = vec![indices.saved_version()];
        if save_input {
            saved.push(self.saved_version());
        }
        let values = input.indexed_reduction(layout, saved);
        (values.into(), indices)
    }
}
