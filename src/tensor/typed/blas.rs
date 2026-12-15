use crate::{is_grad_enabled, numel, DType, Device, Error, Result, ScalarValue};

use crate::tensor::{
    axis::normalize_axis,
    layout::Layout,
    matmul::{matmul_shape, Affine, AffineKind},
    MetaTensor,
};

use super::{
    selection::{signed_sizes, validate_scalar},
    TypedTensor,
};

#[derive(Clone, Copy)]
struct Coefficients {
    beta: ScalarValue,
    alpha: ScalarValue,
}

macro_rules! affine_methods {
    ($($method:ident, $inplace:ident => $kind:ident),+ $(,)?) => {
        $(
            /// Computes `beta * self + alpha * product(left, right)` for the specified ranks.
            pub fn $method(&self, left: &Self, right: &Self, beta: ScalarValue, alpha: ScalarValue) -> Result<Self> {
                self.affine(left, right, Coefficients { beta, alpha }, AffineKind::$kind, false)
            }

            /// Writes the affine product into this tensor, preserving its shape and dtype.
            pub fn $inplace(&self, left: &Self, right: &Self, beta: ScalarValue, alpha: ScalarValue) -> Result<()> {
                self.check_pointwise_write(self)?;
                if is_grad_enabled() && (left.requires_grad() || right.requires_grad()) {
                    return Err(Error::InvalidArgument("in-place matrix products require autograd recording off for tracked inputs"));
                }
                let result = self.affine(left, right, Coefficients { beta, alpha }, AffineKind::$kind, true)?;
                self.store_pointwise(&result)
            }
        )+
    };
}

impl TypedTensor {
    affine_methods!(
        addmm, addmm_ => Matrix,
        addmv, addmv_ => Vector,
        baddbmm, baddbmm_ => Batched,
        addbmm, addbmm_ => BatchSum,
        addr, addr_ => Outer,
    );
    /// Multiplies two matrices without batch broadcasting.
    pub fn mm(&self, other: &Self) -> Result<Self> {
        require_ranks(self, other, (2, 2))?;
        self.matrix_product(other, self.dtype())
    }

    /// Multiplies equally sized batches of matrices.
    pub fn bmm(&self, other: &Self) -> Result<Self> {
        require_batches(self, other)?;
        self.matrix_product(other, other.dtype())
    }

    /// Multiplies I8 matrices and accumulates into I32.
    pub fn int_mm(&self, other: &Self) -> Result<Self> {
        require_ranks(self, other, (2, 2))?;
        self.common_device(other, false)?;
        match (self, other) {
            (Self::I8(left), Self::I8(right)) => {
                left.integer_matmul_as::<i32>(right).map(Self::from)
            }
            (Self::Meta(_), Self::Meta(_))
                if self.dtype() == DType::I8 && other.dtype() == DType::I8 =>
            {
                MetaTensor::matrix_product(self, other, DType::I32).map(Self::from)
            }
            _ => Err(Error::InvalidArgument("int_mm requires I8 matrices")),
        }
    }

    /// Writes an I8 matrix product into a contiguous I32 tensor of the result shape.
    pub fn int_mm_out(&self, other: &Self, output: &Self) -> Result<()> {
        self.common_device(output, false)?;
        require_ranks(self, other, (2, 2))?;
        let shape = matmul_shape(self.shape(), other.shape())?.shape;
        if output.dtype() != DType::I32 || output.shape() != shape || !output.is_contiguous() {
            return Err(Error::InvalidArgument(
                "int_mm requires a contiguous I32 output of the matrix product shape",
            ));
        }
        output.store_pointwise(&self.int_mm(other)?)
    }

    /// Multiplies a matrix by a vector.
    pub fn mv(&self, other: &Self) -> Result<Self> {
        require_ranks(self, other, (2, 1))?;
        self.matrix_product(other, self.dtype().promote(other.dtype()))
    }

    /// Computes a vector dot product without conjugating either input.
    pub fn dot(&self, other: &Self) -> Result<Self> {
        require_ranks(self, other, (1, 1))?;
        require_same_dtype(self.dtype(), other.dtype())?;
        self.matrix_product(other, self.dtype())
    }

    /// Computes a vector dot product with conjugation of the first input.
    pub fn vdot(&self, other: &Self) -> Result<Self> {
        self.conj().dot(other)
    }

    /// Forms an outer product without conjugating either input.
    pub fn outer(&self, other: &Self) -> Result<Self> {
        require_ranks(self, other, (1, 1))?;
        self.unsqueeze(1)?.mul(other)
    }

    /// Contracts the last dimensions or multiplies when an operand is scalar.
    pub fn inner(&self, other: &Self) -> Result<Self> {
        self.common_device(other, false)?;
        let (Some(&left), Some(&right)) = (self.shape().last(), other.shape().last()) else {
            return self.mul(other);
        };
        if left != right {
            return Err(Error::InvalidArgument(
                "inner dimensions must have the same length",
            ));
        }
        self.tensordot(other, &[-1], &[-1])
    }

    /// Contracts paired dimensions, retaining the uncontracted axes in input order.
    pub fn tensordot(
        &self,
        other: &Self,
        left_axes: &[isize],
        right_axes: &[isize],
    ) -> Result<Self> {
        self.common_device(other, false)?;
        require_same_dtype(self.dtype(), other.dtype())?;
        if left_axes.len() != right_axes.len() {
            return Err(Error::InvalidArgument(
                "tensordot requires equal numbers of axes",
            ));
        }
        let left_axes = contraction_axes(self.shape().len(), left_axes)?;
        let right_axes = contraction_axes(other.shape().len(), right_axes)?;
        let mut left = self.clone();
        let mut right = other.clone();
        let mut contracted = Vec::with_capacity(left_axes.len());
        for (&l, &r) in left_axes.iter().zip(&right_axes) {
            let l_size = self.shape()[l];
            let r_size = other.shape()[r];
            if r_size == 1 {
                left = left.sum_dims(Some(&[l as isize]), true, Some(self.dtype()))?;
            } else if l_size == 1 {
                right = right.sum_dims(Some(&[r as isize]), true, Some(other.dtype()))?;
            } else if l_size != r_size {
                return Err(Error::InvalidArgument(
                    "contracted dimensions must match or broadcast",
                ));
            } else {
                contracted.push(l_size);
            }
        }
        let left_free = free_axes(left.shape().len(), &left_axes);
        let right_free = free_axes(right.shape().len(), &right_axes);
        let output_shape: Vec<_> = left_free
            .iter()
            .map(|&axis| left.shape()[axis])
            .chain(right_free.iter().map(|&axis| right.shape()[axis]))
            .collect();
        let (left_shape, right_shape) = output_shape.split_at(left_free.len());
        let (left_size, right_size) = (numel(left_shape)?, numel(right_shape)?);
        let contracted = numel(&contracted)?;
        let left = left.permute(&axes_in_order(left_free, left_axes))?;
        let right = right.permute(&axes_in_order(right_axes, right_free))?;
        let product = if left_size != 1 || right_size != 1 {
            left.reshape(&[left_size, contracted])?
                .mm(&right.reshape(&[contracted, right_size])?)?
        } else if left.is_contiguous() && right.is_contiguous() {
            left.reshape(&[contracted])?
                .dot(&right.reshape(&[contracted])?)?
        } else {
            left.squeeze()
                .mul(&right.squeeze())?
                .sum_dims(None, false, Some(self.dtype()))?
        };
        product.reshape(&output_shape)
    }

    fn matrix_product(&self, other: &Self, meta_dtype: DType) -> Result<Self> {
        if self.common_device(other, false)? == Device::Meta {
            return MetaTensor::matrix_product(self, other, meta_dtype).map(Self::from);
        }
        self.matmul(other)
    }

    fn affine(
        &self,
        left: &Self,
        right: &Self,
        coefficients: Coefficients,
        kind: AffineKind,
        inplace: bool,
    ) -> Result<Self> {
        let Coefficients { beta, alpha } = coefficients;
        let device = self.common_device(left, false)?;
        self.common_device(right, false)?;
        if inplace && kind == AffineKind::Outer {
            self.check_overlap(left, false)?;
            self.check_overlap(right, false)?;
        }
        match kind {
            AffineKind::Matrix => require_ranks(left, right, (2, 2))?,
            AffineKind::Vector => require_ranks(left, right, (2, 1))?,
            AffineKind::Batched | AffineKind::BatchSum => require_batches(left, right)?,
            AffineKind::Outer => require_ranks(left, right, (1, 1))?,
        }
        let dtype = self.affine_dtype(left, right, device, kind)?;
        let backward_errors = [
            affine_gradient_error(left, Some(right), dtype, device, kind),
            affine_gradient_error(right, Some(left), dtype, device, kind),
            affine_gradient_error(self, None, dtype, device, kind),
        ];
        let versions = [left.saved_version(), right.saved_version()];
        let (left, right) = if kind == AffineKind::Outer {
            (left.unsqueeze(1)?, right.unsqueeze(0)?)
        } else {
            (left.clone(), right.clone())
        };
        let mut shape = matmul_shape(left.shape(), right.shape())?.shape;
        if kind == AffineKind::BatchSum {
            shape.remove(0);
        }
        if inplace && (self.shape() != shape || !dtype.can_cast(self.dtype())) {
            return Err(Error::InvalidArgument(
                "affine product result must fit the in-place destination",
            ));
        }
        validate_coefficients(dtype, kind, device, [beta, alpha])?;
        let bias = self.expand(&signed_sizes(&shape)?)?;
        let len = numel(&shape)?;
        let layout = if kind != AffineKind::Outer {
            Layout::dense(shape, len)
        } else if device == Device::Cpu {
            Layout::iterator_dense(shape, len, &[bias.layout(), left.layout(), right.layout()])
        } else {
            let mut operands = Vec::with_capacity(3);
            if beta.parts_f64() != (0.0, 0.0) {
                operands.push(bias.layout());
            }
            operands.extend([left.layout(), right.layout()]);
            Layout::ordered_dense(shape, len, &operands)
        };
        if device == Device::Meta {
            let mut saved = Vec::new();
            if right.requires_grad() {
                saved.push(versions[0].clone());
            }
            if left.requires_grad() {
                saved.push(versions[1].clone());
            }
            let output = MetaTensor::operation(layout, dtype, [self, &left, &right], saved);
            return Ok(
                if let Some(message) = backward_errors.into_iter().flatten().next() {
                    output.with_backward_error(message)
                } else {
                    output
                }
                .into(),
            );
        }
        let options = Affine {
            layout,
            kind,
            alpha,
            beta,
            backward_errors,
        };
        let bias = bias.to_dtype(dtype)?;
        let left = left.to_dtype(dtype)?;
        let right = right.to_dtype(dtype)?;
        macro_rules! dispatch {
            (numeric: $($numeric:ident),+; integer: $($integer:ident),+) => {
                match (bias, left, right) {
                    $((Self::$numeric(bias), Self::$numeric(left), Self::$numeric(right)) =>
                        bias.affine_product(&left, &right, options, versions)?.into(),)+
                    $((Self::$integer(bias), Self::$integer(left), Self::$integer(right)) =>
                        bias.integer_affine_product(&left, &right, options)?.into(),)+
                    _ => unreachable!("affine operands share a supported CPU dtype"),
                }
            };
        }
        Ok(dispatch!(numeric: F16, BF16, F32, F64, C64, C128; integer: Bool, U8, I8, I16, I32, I64))
    }

    fn affine_dtype(
        &self,
        left: &Self,
        right: &Self,
        device: Device,
        kind: AffineKind,
    ) -> Result<DType> {
        let matrices = left.dtype().promote(right.dtype());
        let dtype = match (device, kind) {
            (Device::Meta, AffineKind::BatchSum) => self.dtype(),
            (Device::Meta, AffineKind::Batched) => {
                require_same_dtype(left.dtype(), right.dtype())?;
                require_same_dtype(self.dtype(), left.dtype())?;
                self.dtype()
            }
            (Device::Meta, _) => self.dtype().result_type(self.shape().len(), matrices, 1),
            (_, AffineKind::Outer) => self.dtype().promote(matrices),
            (_, kind) => {
                require_same_dtype(left.dtype(), right.dtype())?;
                if kind != AffineKind::Vector {
                    require_same_dtype(self.dtype(), left.dtype())?;
                }
                left.dtype()
            }
        };
        if device == Device::Cpu
            && (dtype == DType::C32 || (dtype == DType::Bool && kind != AffineKind::Outer))
        {
            return Err(Error::InvalidArgument(
                "CPU affine product does not support this dtype",
            ));
        }
        Ok(dtype)
    }
}

fn affine_gradient_error(
    input: &TypedTensor,
    partner: Option<&TypedTensor>,
    dtype: DType,
    device: Device,
    kind: AffineKind,
) -> Option<&'static str> {
    if !input.requires_grad() {
        return None;
    }
    if device == Device::Cpu
        && kind == AffineKind::Outer
        && partner.is_some_and(|partner| partner.dtype() != dtype)
    {
        return Some("CPU addr backward requires a matching dtype for the saved vector");
    }
    if dtype.is_complex() && !input.dtype().is_complex() {
        return Some("affine backward cannot pass a complex gradient to this real input");
    }
    None
}

fn validate_coefficients(
    dtype: DType,
    kind: AffineKind,
    device: Device,
    values: [ScalarValue; 2],
) -> Result<()> {
    for value in values {
        if kind == AffineKind::Outer {
            let integral = matches!(value, ScalarValue::Bool(_) | ScalarValue::Integer(_));
            if (matches!(value, ScalarValue::Bool(_)) && dtype != DType::Bool)
                || (!integral && !dtype.is_differentiable())
                || (device == Device::Meta
                    && value.wrapped_dtype().is_complex()
                    && !dtype.is_complex())
            {
                return Err(Error::InvalidArgument(
                    "addr coefficients must match the result's scalar category",
                ));
            }
        }
        if device == Device::Cpu {
            let scalar_dtype = if matches!(dtype, DType::F16 | DType::BF16)
                && !matches!(kind, AffineKind::Outer | AffineKind::Vector)
            {
                DType::F32
            } else {
                dtype
            };
            validate_scalar(value, scalar_dtype)?;
        }
    }
    Ok(())
}

fn require_ranks(left: &TypedTensor, right: &TypedTensor, ranks: (usize, usize)) -> Result<()> {
    if (left.shape().len(), right.shape().len()) != ranks {
        return Err(Error::InvalidArgument(
            "matrix product requires the operation's specified operand ranks",
        ));
    }
    Ok(())
}

fn require_batches(left: &TypedTensor, right: &TypedTensor) -> Result<()> {
    require_ranks(left, right, (3, 3))?;
    if left.shape()[0] != right.shape()[0] {
        return Err(Error::InvalidArgument(
            "batched matrix products require equal batch sizes",
        ));
    }
    Ok(())
}

fn require_same_dtype(left: DType, right: DType) -> Result<()> {
    if left != right {
        return Err(Error::InvalidArgument(
            "matrix product operands must have matching dtypes",
        ));
    }
    Ok(())
}

fn contraction_axes(rank: usize, dims: &[isize]) -> Result<Vec<usize>> {
    let mut axes = Vec::with_capacity(dims.len());
    for &dim in dims {
        let axis = normalize_axis(dim, rank)?;
        if axes.contains(&axis) {
            return Err(Error::InvalidArgument(
                "a tensordot axis cannot be contracted twice",
            ));
        }
        axes.push(axis);
    }
    Ok(axes)
}

fn free_axes(rank: usize, contracted: &[usize]) -> Vec<usize> {
    (0..rank)
        .filter(|axis| !contracted.contains(axis))
        .collect()
}

fn axes_in_order(first: Vec<usize>, second: Vec<usize>) -> Vec<isize> {
    first
        .into_iter()
        .chain(second)
        .map(|dim| dim as isize)
        .collect()
}
