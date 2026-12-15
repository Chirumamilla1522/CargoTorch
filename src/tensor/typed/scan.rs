use crate::{
    is_grad_enabled, no_grad, Complex32, Complex64, DType, Error, NumericElement, NumericMath,
    Result, TensorElement,
};

use super::super::{axis::AxisLanes, layout::Layout, CpuTensor};
use super::TypedTensor;

impl TypedTensor {
    /// Returns prefix sums along an axis. Integral and boolean inputs default to I64.
    pub fn cumsum(&self, dim: isize, dtype: Option<DType>) -> Result<Self> {
        self.arithmetic_scan(dim, dtype, false)
    }

    /// Returns prefix products along an axis, including inputs that contain zeros.
    pub fn cumprod(&self, dim: isize, dtype: Option<DType>) -> Result<Self> {
        self.arithmetic_scan(dim, dtype, true)
    }

    fn arithmetic_scan(&self, dim: isize, dtype: Option<DType>, product: bool) -> Result<Self> {
        let default = if self.dtype().is_differentiable() {
            self.dtype()
        } else {
            DType::I64
        };
        let dtype = dtype.unwrap_or(default);
        let lanes = AxisLanes::new(self.shape(), dim)?;
        if let Self::Meta(input) = self {
            let saved = product.then(|| self.saved_version()).into_iter().collect();
            let layout = Layout::dense(self.shape().to_vec(), lanes.len);
            return Ok(input.reduction(layout, dtype, saved, product).into());
        }
        if matches!(dtype, DType::Bool | DType::C32) && !self.shape().is_empty() && lanes.len != 0 {
            return Err(Error::InvalidArgument(
                "arithmetic scan is unsupported for this CPU dtype",
            ));
        }
        let input = no_grad(|| self.to_dtype(dtype))?;
        Ok(match input {
            Self::F16(input) => self.cpu_scan::<_, f32>(&input, lanes, product),
            Self::BF16(input) => self.cpu_scan::<_, f32>(&input, lanes, product),
            Self::F32(input) => self.cpu_scan::<_, f64>(&input, lanes, product),
            Self::F64(input) => self.cpu_scan::<_, f64>(&input, lanes, product),
            Self::C32(input) => self.cpu_scan::<_, Complex32>(&input, lanes, product),
            Self::C64(input) => self.cpu_scan::<_, Complex64>(&input, lanes, product),
            Self::C128(input) => self.cpu_scan::<_, Complex64>(&input, lanes, product),
            input => with_tensor!(
                &input,
                |input| Self::from(input.integer_scan(lanes, product)),
                meta | _input | unreachable!("dispatched Meta scan above")
            ),
        })
    }

    fn cpu_scan<T: NumericElement, A: NumericMath>(
        &self,
        converted: &CpuTensor<T>,
        lanes: AxisLanes,
        product: bool,
    ) -> Self
    where
        Self: From<CpuTensor<T>>,
    {
        if self.dtype() == T::DTYPE || !is_grad_enabled() || !self.requires_grad() {
            return converted.numeric_scan::<A>(lanes, product).into();
        }
        let error = if product && lanes.width > 1 && lanes.len > 1 {
            self.cpu_cumprod_error(T::DTYPE)
        } else {
            None
        };
        macro_rules! scan {
            ($source:ident) => {
                converted
                    .scan_from::<A, _>($source, lanes, product, error)
                    .into()
            };
        }
        match self {
            Self::F16(source) => scan!(source),
            Self::BF16(source) => scan!(source),
            Self::F32(source) => scan!(source),
            Self::F64(source) => scan!(source),
            Self::C32(source) => scan!(source),
            Self::C64(source) => scan!(source),
            Self::C128(source) => scan!(source),
            _ => unreachable!("only floating-point or complex inputs can require gradients"),
        }
    }

    fn cpu_cumprod_error(&self, dtype: DType) -> Option<&'static str> {
        let input_dtype = self.dtype();
        if !is_grad_enabled()
            || !self.requires_grad()
            || !dtype.is_differentiable()
            || input_dtype == dtype
        {
            return None;
        }
        if !input_dtype.is_complex() && dtype.is_complex() {
            return Some("CPU cumprod cannot backpropagate a complex product into a real input");
        }
        if input_dtype.promote(dtype) != input_dtype
            && with_tensor!(
                self,
                |input| input.data().contains(&<_ as TensorElement>::ZERO),
                meta | _input | unreachable!("dispatched Meta cumprod above")
            )
        {
            return Some("CPU cumprod backward with zeros requires matching promoted input dtype");
        }
        None
    }

    /// Computes the logarithm of cumulative sums of exponentials along an axis.
    pub fn logcumsumexp(&self, dim: isize) -> Result<Self> {
        let lanes = AxisLanes::new(self.shape(), dim)?;
        if let Self::Meta(input) = self {
            let layout = Layout::dense(self.shape().to_vec(), lanes.len);
            return Ok(input
                .reduction(layout, self.dtype(), vec![self.saved_version()], true)
                .into());
        }
        if !self.dtype().is_differentiable() || self.dtype() == DType::C32 {
            return Err(Error::InvalidArgument(
                "logcumsumexp is unsupported for this CPU dtype",
            ));
        }
        Ok(with_tensor!(
            self,
            |input| Self::from(input.logarithmic_scan(lanes)),
            meta | _input | unreachable!("dispatched Meta logarithmic scan above")
        ))
    }
}
