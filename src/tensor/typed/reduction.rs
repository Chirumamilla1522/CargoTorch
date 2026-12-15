use crate::{BFloat16, Complex, DType, Error, Float16, Result};

use super::super::{
    moments::MomentOptions,
    reduction::{
        float_logsumexp, validate_arithmetic, Arithmetic, Extreme, ReductionPlan, Truth,
        AMINMAX_BACKWARD,
    },
    MetaTensor,
};
use super::TypedTensor;

impl TypedTensor {
    /// Sums all elements, promoting integral and boolean inputs to I64.
    pub fn sum(&self) -> Result<Self> {
        self.sum_dims(None, false, None)
    }

    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.sum_dims(Some(&[dim]), keepdim, None)
    }

    /// Sums across dimensions added or expanded by broadcasting from `shape`.
    pub fn sum_to_size(&self, shape: &[usize]) -> Result<Self> {
        if shape.is_empty() {
            return self.sum();
        }
        if self.shape() == shape {
            return Ok(self.clone());
        }
        let leading =
            self.shape()
                .len()
                .checked_sub(shape.len())
                .ok_or_else(|| Error::Broadcast {
                    left: shape.to_vec(),
                    right: self.shape().to_vec(),
                })?;
        let mut dims: Vec<_> = (0..leading as isize).collect();
        for (axis, (&target, &input)) in shape.iter().zip(&self.shape()[leading..]).enumerate() {
            if target != input {
                if target != 1 {
                    return Err(Error::Broadcast {
                        left: shape.to_vec(),
                        right: self.shape().to_vec(),
                    });
                }
                dims.push((axis + leading) as isize);
            }
        }
        let reduction = self.sum_dims(Some(&dims), true, None)?;
        if leading == 0 {
            Ok(reduction)
        } else {
            reduction.reshape(shape)
        }
    }

    /// Reduces the specified axes. An absent or empty slice reduces all axes.
    pub fn sum_dims(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        self.arithmetic(Arithmetic::Sum, dims, keepdim, dtype)?
            .sum_gradient(self, dims, keepdim)
    }

    pub fn mean(&self) -> Result<Self> {
        self.mean_dims(None, false, None)
    }

    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.mean_dims(Some(&[dim]), keepdim, None)
    }

    /// Computes an arithmetic mean over the given axes with an optional output dtype.
    pub fn mean_dims(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        self.arithmetic(Arithmetic::Mean, dims, keepdim, dtype)
    }

    /// Multiplies all values, promoting integral and boolean inputs to I64 by default.
    pub fn prod(&self, dtype: Option<DType>) -> Result<Self> {
        self.arithmetic(Arithmetic::Product, None, false, dtype)
    }

    pub fn prod_dim(&self, dim: isize, keepdim: bool, dtype: Option<DType>) -> Result<Self> {
        self.arithmetic(Arithmetic::ProductDim, Some(&[dim]), keepdim, dtype)
    }

    /// Sums the non-NaN values in each reduction lane.
    pub fn nansum(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        self.arithmetic(Arithmetic::NanSum, dims, keepdim, dtype)
    }

    /// Computes a mean using the non-NaN values and their count.
    pub fn nanmean(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        self.arithmetic(Arithmetic::NanMean, dims, keepdim, dtype)
    }

    fn arithmetic(
        &self,
        op: Arithmetic,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        let input_dtype = self.dtype();
        let default = if matches!(op, Arithmetic::Mean | Arithmetic::NanMean)
            || input_dtype.is_differentiable()
        {
            input_dtype
        } else {
            DType::I64
        };
        let dtype = dtype.unwrap_or(default);
        validate_arithmetic(op, input_dtype, dtype, self.is_meta())?;
        let plan = ReductionPlan::new(self.shape(), dims, keepdim, true)?;
        let input_version = self.saved_version();
        if let Self::Meta(input) = self {
            let saved = op
                .saves_input()
                .then_some(input_version)
                .into_iter()
                .collect();
            return Ok(input
                .reduction(plan.layout(), dtype, saved, op.is_product())
                .into());
        }
        plan.check_capacity(dtype.item_size().max(8))?;
        let input = self.to_dtype(dtype)?;
        let version = &input_version;
        Ok(match input {
            Self::F16(input) => input.numeric_reduce(plan, op, version).into(),
            Self::BF16(input) => input.numeric_reduce(plan, op, version).into(),
            Self::F32(input) => input.numeric_reduce(plan, op, version).into(),
            Self::F64(input) => input.numeric_reduce(plan, op, version).into(),
            Self::C64(input) => input.numeric_reduce(plan, op, version).into(),
            Self::C128(input) => input.numeric_reduce(plan, op, version).into(),
            input => with_tensor!(
                &input,
                |input| input.integer_reduce(plan, op).map(Self::from),
                meta | _input | unreachable!("dispatched Meta reduction above")
            )?,
        })
    }

    pub fn all(&self) -> Result<Self> {
        self.all_dims(None, false)
    }

    /// Tests whether all values are nonzero. An explicit empty slice tests elements individually.
    pub fn all_dims(&self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        self.truth_reduce(Truth::All, dims, keepdim)
    }

    pub fn any(&self) -> Result<Self> {
        self.any_dims(None, false)
    }

    /// Tests whether any value is nonzero. An explicit empty slice tests elements individually.
    pub fn any_dims(&self, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        self.truth_reduce(Truth::Any, dims, keepdim)
    }

    pub fn count_nonzero(&self, dim: Option<isize>) -> Result<Self> {
        self.truth_reduce(Truth::Count, dim.as_ref().map(std::slice::from_ref), false)
    }

    pub fn count_nonzero_dims(&self, dims: &[isize]) -> Result<Self> {
        self.truth_reduce(Truth::Count, Some(dims), false)
    }

    fn truth_reduce(&self, op: Truth, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        let count = matches!(op, Truth::Count);
        let dtype = if count {
            DType::I64
        } else if self.dtype() == DType::U8 {
            DType::U8
        } else {
            DType::Bool
        };
        let plan = ReductionPlan::new(self.shape(), dims, keepdim, count)?;
        if let Self::Meta(_) = self {
            let layout = if !count && dims.is_some_and(<[_]>::is_empty) {
                self.layout().preserved_dense()
            } else {
                plan.layout()
            };
            return Ok(MetaTensor::leaf(layout, dtype, false).into());
        }
        plan.check_capacity(8)?;
        with_tensor!(
            self,
            |input| {
                match dtype {
                    DType::I64 => input.truth_reduce::<i64>(plan, op).map(Self::from),
                    DType::U8 => input.truth_reduce::<u8>(plan, op).map(Self::from),
                    _ => input.truth_reduce::<bool>(plan, op).map(Self::from),
                }
            },
            meta | _input | unreachable!("dispatched Meta reduction above")
        )
    }

    /// Reduces along the given axes and splits gradients evenly among matching extrema.
    pub fn amin(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        self.extreme(Extreme::Min, Some(dims), keepdim)
    }

    pub fn amax(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        self.extreme(Extreme::Max, Some(dims), keepdim)
    }

    pub fn min(&self) -> Result<Self> {
        self.extreme(Extreme::Min, None, false)
    }

    pub fn max(&self) -> Result<Self> {
        self.extreme(Extreme::Max, None, false)
    }

    /// Returns the minimum values and their first indices along an axis.
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.indexed_extreme(Extreme::Min, dim, keepdim)
    }

    /// Returns the maximum values and their first indices along an axis.
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        self.indexed_extreme(Extreme::Max, dim, keepdim)
    }

    pub fn argmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        self.arg_extreme(Extreme::Min, dim, keepdim)
    }

    pub fn argmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        self.arg_extreme(Extreme::Max, dim, keepdim)
    }

    /// Returns the minimum and maximum together. As in PyTorch, this operator has no derivative.
    pub fn aminmax(&self, dim: Option<isize>, keepdim: bool) -> Result<(Self, Self)> {
        let plan = ReductionPlan::new(
            self.shape(),
            dim.as_ref().map(std::slice::from_ref),
            keepdim,
            true,
        )?;
        plan.require_nonempty_lanes()?;
        if let Self::Meta(input) = self {
            let output = || {
                input
                    .unsupported_backward(plan.layout(), AMINMAX_BACKWARD)
                    .into()
            };
            return Ok((output(), output()));
        }
        plan.check_capacity(self.dtype().item_size() * 4)?;
        self.check_cpu_ordered(false)?;
        Ok(with_tensor!(
            self,
            |input| {
                let (min, max) = input.aminmax_reduce(plan);
                (min.into(), max.into())
            },
            meta | _input | unreachable!("dispatched Meta reduction above")
        ))
    }

    fn extreme(&self, op: Extreme, dims: Option<&[isize]>, keepdim: bool) -> Result<Self> {
        let plan = ReductionPlan::new(self.shape(), dims, keepdim, true)?;
        let global = dims.is_none();
        if !global || !self.is_meta() {
            plan.require_nonempty_lanes()?;
        }
        if let Self::Meta(input) = self {
            return Ok(input
                .reduction(
                    plan.layout(),
                    self.dtype(),
                    vec![self.saved_version()],
                    true,
                )
                .into());
        }
        plan.check_capacity(self.dtype().item_size().max(8))?;
        self.check_cpu_ordered(false)?;
        Ok(with_tensor!(
            self,
            |input| Self::from(input.extreme_reduce(plan, op, global)),
            meta | _input | unreachable!("dispatched Meta reduction above")
        ))
    }

    fn indexed_extreme(&self, op: Extreme, dim: isize, keepdim: bool) -> Result<(Self, Self)> {
        let plan = ReductionPlan::new(self.shape(), Some(&[dim]), keepdim, true)?;
        if let Self::Meta(input) = self {
            let indices: Self = MetaTensor::leaf(plan.layout(), DType::I64, false).into();
            let values = input.reduction(
                plan.layout(),
                self.dtype(),
                vec![indices.saved_version()],
                false,
            );
            return Ok((values.into(), indices));
        }
        plan.require_nonempty_lanes()?;
        plan.check_capacity(self.dtype().item_size().max(8))?;
        self.check_cpu_ordered(false)?;
        with_tensor!(
            self,
            |input| input
                .indexed_extreme(plan, op, dim)
                .map(|(values, indices)| (values.into(), indices.into())),
            meta | _input | unreachable!("dispatched Meta reduction above")
        )
    }

    fn arg_extreme(&self, op: Extreme, dim: Option<isize>, keepdim: bool) -> Result<Self> {
        let plan = ReductionPlan::new(
            self.shape(),
            dim.as_ref().map(std::slice::from_ref),
            keepdim,
            true,
        )?;
        plan.require_nonempty_lanes()?;
        if let Self::Meta(_) = self {
            return Ok(MetaTensor::leaf(plan.layout(), DType::I64, false).into());
        }
        plan.check_capacity(self.dtype().item_size().max(8))?;
        self.check_cpu_ordered(true)?;
        with_tensor!(
            self,
            |input| input.arg_reduce(plan, op, dim).map(Self::from),
            meta | _input | unreachable!("dispatched Meta reduction above")
        )
    }

    fn check_cpu_ordered(&self, index_only: bool) -> Result<()> {
        if self.dtype().is_complex() || (index_only && self.dtype() == DType::Bool) {
            return Err(Error::InvalidArgument(
                "ordered reduction is unsupported for this CPU dtype",
            ));
        }
        Ok(())
    }

    /// Computes the logarithm of summed exponentials using a per-lane maximum shift.
    pub fn logsumexp(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        let dtype = if self.dtype().is_differentiable() {
            self.dtype()
        } else {
            DType::F32
        };
        let mut keepdim = keepdim;
        if dims.is_empty() && self.numel() != 0 && !self.shape().is_empty() && !keepdim {
            if !self.is_meta() {
                return Err(Error::InvalidArgument(
                    "logsumexp requires explicit axes when keepdim is false",
                ));
            }
            // Meta broadcasts the scalar reduction against an unsqueezed maximum.
            keepdim = true;
        }
        let plan = ReductionPlan::new(self.shape(), Some(dims), keepdim, true)?;
        if let Self::Meta(input) = self {
            return Ok(input
                .reduction(plan.layout(), dtype, vec![self.saved_version()], true)
                .into());
        }
        plan.check_capacity(dtype.item_size().max(8))?;
        let input = self.to_dtype(dtype)?;
        Ok(match input {
            Self::F16(input) => float_logsumexp(&input, plan).into(),
            Self::BF16(input) => float_logsumexp(&input, plan).into(),
            Self::F32(input) => float_logsumexp(&input, plan).into(),
            Self::F64(input) => float_logsumexp(&input, plan).into(),
            Self::C64(input) => input
                .logsumexp_reduce(plan, Complex::exp, Complex::ln)
                .into(),
            Self::C128(input) => input
                .logsumexp_reduce(plan, Complex::exp, Complex::ln)
                .into(),
            _ => {
                return Err(Error::InvalidArgument(
                    "CPU complex32 logsumexp is unsupported",
                ))
            }
        })
    }

    /// Computes the variance with the specified degrees-of-freedom correction.
    pub fn var(&self, dims: Option<&[isize]>, correction: f64, keepdim: bool) -> Result<Self> {
        self.moment_reduce(dims, correction, keepdim, false, false)
            .map(|(values, _)| values)
    }

    pub fn std(&self, dims: Option<&[isize]>, correction: f64, keepdim: bool) -> Result<Self> {
        self.moment_reduce(dims, correction, keepdim, true, false)
            .map(|(values, _)| values)
    }

    pub fn var_mean(
        &self,
        dims: Option<&[isize]>,
        correction: f64,
        keepdim: bool,
    ) -> Result<(Self, Self)> {
        let (values, mean) = self.moment_reduce(dims, correction, keepdim, false, true)?;
        Ok((values, mean.expect("requested fused mean")))
    }

    pub fn std_mean(
        &self,
        dims: Option<&[isize]>,
        correction: f64,
        keepdim: bool,
    ) -> Result<(Self, Self)> {
        let (values, mean) = self.moment_reduce(dims, correction, keepdim, true, true)?;
        Ok((values, mean.expect("requested fused mean")))
    }

    fn moment_reduce(
        &self,
        dims: Option<&[isize]>,
        correction: f64,
        keepdim: bool,
        standard_deviation: bool,
        with_mean: bool,
    ) -> Result<(Self, Option<Self>)> {
        if !self.dtype().is_differentiable() {
            return Err(Error::InvalidArgument(
                "variance requires a floating-point or complex dtype",
            ));
        }
        let plan = ReductionPlan::new(self.shape(), dims, keepdim, true)?;
        let options = MomentOptions {
            correction,
            standard_deviation,
            with_mean,
            global_backward: dims.is_none() || self.shape().is_empty(),
        };
        if let Self::Meta(input) = self {
            let dtype = match self.dtype() {
                DType::C32 => DType::F16,
                DType::C64 => DType::F32,
                DType::C128 => DType::F64,
                dtype => dtype,
            };
            let result = input.reduction(
                plan.layout(),
                dtype,
                vec![self.saved_version()],
                standard_deviation,
            );
            let mean = with_mean.then(|| {
                input
                    .reduction(plan.layout(), self.dtype(), Vec::new(), false)
                    .into()
            });
            return Ok((result.into(), mean));
        }
        macro_rules! reduce {
            ($input:ident, $real:ty) => {{
                let (values, mean) = $input.moment_reduce::<$real>(plan, options)?;
                Ok((values.into(), mean.map(Self::from)))
            }};
        }
        match self {
            Self::F16(input) => reduce!(input, Float16),
            Self::BF16(input) => reduce!(input, BFloat16),
            Self::F32(input) => reduce!(input, f32),
            Self::F64(input) => reduce!(input, f64),
            Self::C32(input) => reduce!(input, Float16),
            Self::C64(input) => reduce!(input, f32),
            Self::C128(input) => reduce!(input, f64),
            _ => unreachable!("variance dtypes were validated"),
        }
    }
}
