use crate::{is_grad_enabled, numel, DType, Error, FloatElement, Result, ScalarValue};

use crate::tensor::{
    axis::{axis_mask, normalize_axis},
    broadcast_shape,
    layout::Layout,
    reduction::ReductionPlan,
    unary::UnarySaved,
    CpuTensor, MetaTensor, SavedVersion,
};

use super::{
    selection::{signed_sizes, validate_scalar},
    TypedTensor,
};

macro_rules! norm_out_methods {
    ($($name:ident => $operation:ident($($arg:ident: $ty:ty),*)),+ $(,)?) => {
        $(
            /// Writes the norm into a preallocated tensor of the result shape and dtype.
            pub fn $name(&self, $($arg: $ty,)* output: &Self) -> Result<()> {
                self.write_norm(output, || self.$operation($($arg),*))
            }
        )+
    };
}

impl TypedTensor {
    norm_out_methods!(
        linalg_vector_norm_out => linalg_vector_norm(order: f64, dims: Option<&[isize]>, keepdim: bool, dtype: Option<DType>),
        norm_dims_out => norm_dims(order: Option<f64>, dims: Option<&[isize]>, keepdim: bool, dtype: Option<DType>),
        frobenius_norm_out => frobenius_norm(dims: &[isize], keepdim: bool),
        linalg_matrix_norm_out => linalg_matrix_norm(order: f64, dims: [isize; 2], keepdim: bool, dtype: Option<DType>),
        linalg_matrix_norm_str_out => linalg_matrix_norm_str(order: &str, dims: [isize; 2], keepdim: bool, dtype: Option<DType>),
        linalg_norm_out => linalg_norm(order: Option<f64>, dims: Option<&[isize]>, keepdim: bool, dtype: Option<DType>),
        linalg_norm_str_out => linalg_norm_str(order: &str, dims: Option<&[isize]>, keepdim: bool, dtype: Option<DType>),
        renorm_out => renorm(order: f64, dim: isize, maxnorm: f64),
    );

    /// Computes a vector norm over the selected axes, or over all elements.
    pub fn linalg_vector_norm(
        &self,
        order: f64,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        self.vector_norm_saving(order, dims, keepdim, dtype, &[])
    }

    fn write_norm(&self, output: &Self, evaluate: impl FnOnce() -> Result<Self>) -> Result<()> {
        self.common_device(output, false)?;
        output.check_pointwise_write(output)?;
        if is_grad_enabled() && self.requires_grad() {
            return Err(Error::InvalidArgument(
                "norm out requires autograd recording off for tracked inputs",
            ));
        }
        let result = evaluate()?;
        if output.shape() != result.shape() || output.dtype() != result.dtype() {
            return Err(Error::InvalidArgument(
                "norm out requires the result shape and dtype",
            ));
        }
        output.store_pointwise(&result)
    }

    /// The legacy whole-tensor ATen norm.
    pub fn norm(&self, order: f64) -> Result<Self> {
        self.linalg_vector_norm(order, None, false, None)
    }

    /// Keeps a single axis in the legacy weight-norm reduction. A dimension of -1
    /// computes the norm of the whole tensor.
    pub fn norm_except_dim(&self, order: i64, dim: isize) -> Result<Self> {
        if dim == -1 {
            return self.norm(order as f64);
        }
        let rank = self.shape().len();
        let axis = normalize_axis(dim, rank)?;
        let size = self.shape()[axis];
        let size = isize::try_from(size).map_err(|_| Error::ShapeOverflow)?;
        let mut result_shape = vec![1; rank];
        result_shape[axis] = size;
        if dim == rank as isize - 1 && axis != 0 {
            self.contiguous()
                .view(&[-1, size])?
                .linalg_vector_norm(order as f64, Some(&[0]), false, None)?
                .view(&result_shape)
        } else {
            let leading = self.transpose(0, dim)?.contiguous();
            let result = leading.view(&[size, -1])?.linalg_vector_norm(
                order as f64,
                Some(&[1]),
                false,
                None,
            )?;
            let mut shape = vec![1; rank];
            shape[0] = size;
            result.view(&shape)?.transpose(0, dim)
        }
    }

    /// The legacy ATen norm with optional axes and dtype.
    pub fn norm_dims(
        &self,
        order: Option<f64>,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        if dtype.is_some() && self.dtype().is_complex() {
            return Err(Error::InvalidArgument(
                "legacy norm with explicit dtype requires a real input",
            ));
        }
        self.linalg_vector_norm(order.unwrap_or(2.0), dims, keepdim, dtype)
    }

    /// A Frobenius norm over at most two axes, using the legacy ATen rules.
    pub fn frobenius_norm(&self, dims: &[isize], keepdim: bool) -> Result<Self> {
        if dims.len() > 2 {
            return Err(Error::InvalidArgument(
                "Frobenius norm accepts at most two axes",
            ));
        }
        self.linalg_vector_norm(2.0, Some(dims), keepdim, None)
    }

    /// A matrix norm with order 1, -1, infinity, or negative infinity.
    pub fn linalg_matrix_norm(
        &self,
        order: f64,
        dims: [isize; 2],
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        let [mut rows, mut cols] = matrix_axes(self, dims)?;
        if order.is_infinite() {
            std::mem::swap(&mut rows, &mut cols);
        } else if order.abs() != 1.0 {
            return Err(Error::InvalidArgument(
                "matrix norm supports orders 1, -1, and positive or negative infinity",
            ));
        }
        let totals = self.linalg_vector_norm(1.0, Some(&[rows as isize]), keepdim, dtype)?;
        let dim = cols - usize::from(rows < cols && !keepdim);
        if order > 0.0 {
            totals.amax(&[dim as isize], keepdim)
        } else {
            totals.amin(&[dim as isize], keepdim)
        }
    }

    /// A matrix norm with the string order `fro`.
    pub fn linalg_matrix_norm_str(
        &self,
        order: &str,
        dims: [isize; 2],
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        matrix_axes(self, dims)?;
        if order != "fro" {
            return Err(Error::InvalidArgument(
                "the supported matrix norm string order is fro",
            ));
        }
        self.linalg_vector_norm(2.0, Some(&dims), keepdim, dtype)
    }

    /// Dispatches to a vector or matrix norm according to the supplied axes and order.
    pub fn linalg_norm(
        &self,
        order: Option<f64>,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        let matrix = linalg_axes(self, order.is_some(), dims)?;
        if let (Some(order), Some(dims)) = (order, matrix) {
            return self.linalg_matrix_norm(order, dims, keepdim, dtype);
        }
        self.linalg_vector_norm(order.unwrap_or(2.0), dims, keepdim, dtype)
    }

    pub fn linalg_norm_str(
        &self,
        order: &str,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
    ) -> Result<Self> {
        let dims = linalg_axes(self, true, dims)?.ok_or(Error::InvalidArgument(
            "string norm order requires two matrix axes",
        ))?;
        self.linalg_matrix_norm_str(order, dims, keepdim, dtype)
    }

    /// Computes the norm of a broadcasted difference.
    pub fn dist(&self, other: &Self, order: f64) -> Result<Self> {
        let difference = self.sub(other)?;
        difference.vector_norm_saving(
            order,
            None,
            false,
            None,
            &[self.saved_version(), other.saved_version()],
        )
    }

    /// Computes the norm of each last-axis slice of a broadcasted, epsilon-shifted difference.
    pub fn pairwise_distance(
        &self,
        other: &Self,
        order: f64,
        epsilon: f64,
        keepdim: bool,
    ) -> Result<Self> {
        let difference = self.sub(other)?;
        let epsilon = difference.wrapped_pointwise_scalar(ScalarValue::Float(epsilon))?;
        difference
            .add(&epsilon)?
            .linalg_vector_norm(order, Some(&[-1]), keepdim, None)
    }

    /// Computes cosine similarity along the given axis after broadcasting.
    pub fn cosine_similarity(&self, other: &Self, dim: isize, epsilon: f64) -> Result<Self> {
        self.common_device(other, false)?;
        let dtype = self.result_type(other);
        if !dtype.is_floating_point() {
            return Err(Error::InvalidArgument(
                "cosine similarity requires a real floating-point common dtype",
            ));
        }
        let cast_integral = |input: &Self| {
            if input.dtype().is_floating_point() {
                Ok(input.clone())
            } else {
                input.to_dtype(dtype)
            }
        };
        let shape = signed_sizes(&broadcast_shape(self.shape(), other.shape())?)?;
        let left = cast_integral(self)?.expand(&shape)?;
        let right = cast_integral(other)?.expand(&shape)?;
        let normalized = |input: &Self| {
            let norm = input.linalg_vector_norm(2.0, Some(&[dim]), true, None)?;
            input.div(&norm.cosine_denominator(epsilon)?)
        };
        normalized(&left)?
            .mul(&normalized(&right)?)?
            .sum_dims(Some(&[dim]), false, None)
    }

    /// Rescales each slice along `dim` whose norm exceeds `maxnorm`.
    pub fn renorm(&self, order: f64, dim: isize, maxnorm: f64) -> Result<Self> {
        let rank = self.shape().len();
        if rank < 2 || order.is_nan() || order <= 0.0 || maxnorm.is_nan() || maxnorm < 0.0 {
            return Err(Error::InvalidArgument(
                "renorm needs rank at least two, a positive order, and a nonnegative maxnorm",
            ));
        }
        let dim = normalize_axis(dim, rank)?;
        let dtype = self.dtype();
        if !dtype.is_differentiable() {
            return Err(Error::InvalidArgument(
                "renorm requires a floating-point or complex tensor",
            ));
        }
        let dims: Vec<_> = (0..rank)
            .filter(|&axis| axis != dim)
            .map(|axis| axis as isize)
            .collect();
        let plan = ReductionPlan::new(self.shape(), Some(&dims), true, false)?;
        if order == f64::INFINITY {
            plan.require_nonempty_lanes()?;
        }
        let layout = Layout::dense(self.shape().to_vec(), numel(self.shape())?);
        let result = match self {
            Self::Meta(_) => {
                let output =
                    MetaTensor::operation(layout, dtype, [self], vec![self.saved_version()]);
                if dtype == DType::C32 {
                    output.with_backward_error(
                        "Meta complex32 renorm backward has an unsupported dtype",
                    )
                } else {
                    output
                }
                .into()
            }
            Self::F16(input) => input
                .renorm_with::<f32, f32>(layout, plan, order, maxnorm)
                .into(),
            Self::BF16(input) => input
                .renorm_with::<f32, f32>(layout, plan, order, maxnorm)
                .into(),
            Self::F32(input) => input
                .renorm_with::<f32, f64>(layout, plan, order, maxnorm)
                .into(),
            Self::F64(input) => input
                .renorm_with::<f64, f64>(layout, plan, order, maxnorm)
                .into(),
            Self::C64(input) => input
                .renorm_with::<f32, f64>(layout, plan, order, maxnorm)
                .into(),
            Self::C128(input) => input
                .renorm_with::<f64, f64>(layout, plan, order, maxnorm)
                .into(),
            _ => {
                return Err(Error::InvalidArgument(
                    "CPU renorm does not support this dtype",
                ))
            }
        };
        Ok(result)
    }

    pub fn renorm_(&self, order: f64, dim: isize, maxnorm: f64) -> Result<()> {
        self.arithmetic_inplace(self, || self.renorm(order, dim, maxnorm))
    }

    fn cosine_denominator(&self, epsilon: f64) -> Result<Self> {
        if !self.is_meta() {
            validate_scalar(ScalarValue::Float(epsilon), self.dtype())?;
        }
        let layout = self.pointwise_layout(self, self.dtype())?;
        Ok(match self {
            Self::Meta(_) => MetaTensor::operation(layout, self.dtype(), [self], Vec::new()).into(),
            Self::F16(input) => input.cosine_denominator(layout, epsilon).into(),
            Self::BF16(input) => input.cosine_denominator(layout, epsilon).into(),
            Self::F32(input) => input.cosine_denominator(layout, epsilon).into(),
            Self::F64(input) => input.cosine_denominator(layout, epsilon).into(),
            _ => unreachable!("vector norms for real tensors have a real dtype"),
        })
    }

    fn vector_norm_saving(
        &self,
        order: f64,
        dims: Option<&[isize]>,
        keepdim: bool,
        dtype: Option<DType>,
        extra_saved: &[SavedVersion],
    ) -> Result<Self> {
        let dtype = norm_output_dtype(self.dtype(), dtype)?;
        let mut plan = ReductionPlan::new(self.shape(), dims, keepdim, true)?;
        if self.numel() == 0 && (order < 0.0 || order == f64::INFINITY) {
            if self.is_meta() && dims.is_some_and(|dims| dims.iter().any(|&dim| dim < 0)) {
                return Err(Error::InvalidArgument(
                    "Meta negative-order norm on empty input requires nonnegative reduction axes",
                ));
            }
            plan.require_nonempty_lanes()?;
        }
        if self.is_meta() && !keepdim && order != 0.0 && !order.is_infinite() {
            // The Meta decomposition removes singleton axes using their literal indices.
            if let Some(dims) = dims.filter(|dims| !dims.is_empty()) {
                let axes = axis_mask(dims, self.shape().len())?;
                if self
                    .shape()
                    .iter()
                    .enumerate()
                    .all(|(axis, &size)| !axes[axis] || size == 1)
                    && dims.iter().any(|&dim| dim < 0)
                {
                    let dims: Vec<_> = dims.iter().copied().filter(|dim| *dim >= 0).collect();
                    plan = ReductionPlan::new(self.shape(), Some(&dims), false, false)?;
                }
            }
        }
        plan.check_capacity(dtype.item_size())?;
        if self.is_meta() {
            let saved = std::iter::once(self.saved_version())
                .chain(extra_saved.iter().cloned())
                .collect();
            let output = MetaTensor::operation(plan.layout(), dtype, [self], saved).saving_output();
            return Ok(if order == 0.0 {
                output.without_input_gradient()
            } else {
                output
            }
            .into());
        }
        macro_rules! norm_cpu {
            ($($input:ident => [$($result:ident),+]),+ $(,)?) => {
                match (self, dtype) {
                    $($( (Self::$input(input), DType::$result) =>
                        Self::$result(input.vector_norm_to(plan, order, extra_saved)), )+)+
                    _ => unreachable!("validated CPU norm dtypes"),
                }
            };
        }
        Ok(norm_cpu!(
            F16 => [F16, F32, F64], BF16 => [BF16, F32, F64],
            F32 => [F32, F64], F64 => [F64],
            C32 => [F16, F32, F64], C64 => [F32, F64], C128 => [F64],
        ))
    }
}

fn norm_output_dtype(input: DType, dtype: Option<DType>) -> Result<DType> {
    if !input.is_differentiable() {
        return Err(Error::InvalidArgument(
            "norm requires a floating-point or complex tensor",
        ));
    }
    let dtype = dtype.unwrap_or(input);
    if !dtype.is_differentiable()
        || dtype.is_complex() != input.is_complex()
        || input.promote(dtype) != dtype
    {
        return Err(Error::InvalidArgument(
            "norm dtype must preserve the input category and precision",
        ));
    }
    Ok(match dtype {
        DType::C32 => DType::F16,
        DType::C64 => DType::F32,
        DType::C128 => DType::F64,
        _ => dtype,
    })
}

fn matrix_axes(input: &TypedTensor, dims: [isize; 2]) -> Result<[usize; 2]> {
    let rank = input.shape().len();
    if rank < 2 {
        return Err(Error::InvalidArgument(
            "matrix norm requires at least two dimensions",
        ));
    }
    let first = normalize_axis(dims[0], rank)?;
    let second = normalize_axis(dims[1], rank)?;
    if first == second {
        return Err(Error::InvalidArgument("matrix norm requires distinct axes"));
    }
    Ok([first, second])
}

fn linalg_axes(
    input: &TypedTensor,
    explicit_order: bool,
    dims: Option<&[isize]>,
) -> Result<Option<[isize; 2]>> {
    match dims {
        Some(&[first, second]) => Ok(Some([first, second])),
        Some(&[_]) => Ok(None),
        Some(_) => Err(Error::InvalidArgument(
            "linalg norm requires one or two axes",
        )),
        None if !explicit_order || input.shape().len() == 1 => Ok(None),
        None if input.shape().len() == 2 => Ok(Some([0, 1])),
        None => Err(Error::InvalidArgument(
            "a norm with explicit order requires axes for this tensor rank",
        )),
    }
}

impl<T: FloatElement> CpuTensor<T> {
    fn cosine_denominator(&self, layout: crate::tensor::layout::Layout, epsilon: f64) -> Self {
        let lower = T::from_scalar(ScalarValue::Float(epsilon));
        self.unary_in_layout(
            layout,
            UnarySaved::Neither,
            move |norm| {
                if lower.is_nan() || norm < lower {
                    lower
                } else {
                    norm
                }
            },
            |grad, _| grad,
        )
    }
}
