use crate::{DType, Error, QuantileInterpolation, Result, ScalarValue};

use super::super::{quantile::QuantilePlan, MetaTensor};
use super::TypedTensor;

impl TypedTensor {
    /// Computes quantiles with scalar or rank-one probabilities of the same floating dtype.
    pub fn quantile(
        &self,
        q: &Self,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        self.quantile_op(q, dim, keepdim, interpolation, false)
    }

    pub fn quantile_scalar(
        &self,
        q: f64,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        let q = Self::full(
            &[],
            ScalarValue::Float(q),
            self.dtype(),
            self.device(),
            false,
        )?;
        self.quantile(&q, dim, keepdim, interpolation)
    }

    /// Computes quantiles after excluding NaNs from each axis lane.
    pub fn nanquantile(
        &self,
        q: &Self,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        self.quantile_op(q, dim, keepdim, interpolation, true)
    }

    pub fn nanquantile_scalar(
        &self,
        q: f64,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
    ) -> Result<Self> {
        let q = Self::full(
            &[],
            ScalarValue::Float(q),
            self.dtype(),
            self.device(),
            false,
        )?;
        self.nanquantile(&q, dim, keepdim, interpolation)
    }

    fn quantile_op(
        &self,
        q: &Self,
        dim: Option<isize>,
        keepdim: bool,
        interpolation: QuantileInterpolation,
        ignore_nan: bool,
    ) -> Result<Self> {
        self.common_device(q, false)?;
        if self.dtype() != q.dtype() || !matches!(self.dtype(), DType::F32 | DType::F64) {
            return Err(Error::InvalidArgument(
                "quantile requires matching F32 or F64 dtypes",
            ));
        }
        let plan = QuantilePlan::new(self.shape(), q.shape(), dim, keepdim)?;
        match (self, q) {
            (Self::F32(input), Self::F32(q)) => input
                .quantile_reduce(q, plan, interpolation, ignore_nan)
                .map(Self::from),
            (Self::F64(input), Self::F64(q)) => input
                .quantile_reduce(q, plan, interpolation, ignore_nan)
                .map(Self::from),
            (Self::Meta(input), Self::Meta(_)) => {
                if interpolation == QuantileInterpolation::Linear {
                    Ok(
                        MetaTensor::operation(plan.layout, self.dtype(), [self, q], Vec::new())
                            .into(),
                    )
                } else {
                    Ok(input
                        .reduction(plan.layout, self.dtype(), Vec::new(), false)
                        .into())
                }
            }
            _ => unreachable!("validated quantile dtype and device"),
        }
    }
}
