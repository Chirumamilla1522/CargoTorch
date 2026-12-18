use crate::{
    check_length, no_grad, numel, BFloat16, Complex32, Complex64, ComplexFloat16, DType, Device,
    Error, Float16, Result, ScalarValue, TensorElement,
};

use super::{
    axis::normalize_axis,
    broadcast_index, broadcast_shape, broadcast_strides, check_requires_grad,
    compare::{Bitwise, Predicate},
    layout::{strided_span, Layout},
    meta::MetaTensor,
    selection::{IndexWrites, Write},
    Binary, CpuTensor, SavedVersion, Storage,
};

macro_rules! typed_variants {
    ($($variant:ident => $type:ty),+ $(,)?) => {
        /// A strided tensor whose dtype and device are selected at runtime.
        #[derive(Clone, Debug)]
        pub enum TypedTensor {
            $($variant(CpuTensor<$type>),)+
            Meta(MetaTensor),
        }

        $(
            impl From<CpuTensor<$type>> for TypedTensor {
                fn from(tensor: CpuTensor<$type>) -> Self {
                    Self::$variant(tensor)
                }
            }
        )+

        impl TypedTensor {
            /// Creates a CPU tensor from scalars at the requested runtime dtype.
            pub fn from_scalars(
                values: Vec<ScalarValue>, shape: &[usize], dtype: DType, requires_grad: bool,
            ) -> Result<Self> {
                match dtype {
                    $(DType::$variant => Self::new(
                        values.into_iter().map(<$type>::from_scalar).collect(), shape, requires_grad,
                    ),)+
                }
            }

            /// Converts to a different dtype on the current device.
            pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
                if dtype == self.dtype() {
                    return Ok(self.clone());
                }
                macro_rules! cast {
                    ($input:ident) => {
                        match dtype {
                            $(DType::$variant => Self::$variant($input.convert_values())),+
                        }
                    }
                }
                let output = with_tensor!(self, |input| cast!(input), meta |input| Self::from(input.to_dtype(dtype)));
                let from = self.dtype();
                Ok(output.unary_gradient(self, move |g| g.to_dtype(from)))
            }

            fn allocate(
                layout: Layout, span: usize, dtype: DType, device: Device,
                fill: ScalarValue, requires_grad: bool,
            ) -> Result<Self> {
                check_requires_grad(dtype, requires_grad)?;
                if !matches!(device, Device::Cpu | Device::Meta) {
                    return Err(Error::UnsupportedDevice(device));
                }
                span.checked_mul(dtype.item_size())
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                    .ok_or(Error::ShapeOverflow)?;
                if device == Device::Meta {
                    return Ok(MetaTensor::leaf(layout, dtype, requires_grad).into());
                }
                Ok(match dtype {
                    $(DType::$variant => {
                        let value = <$type>::from_scalar(fill);
                        let mut values = Vec::new();
                        values.try_reserve_exact(span)
                            .map_err(|_| Error::InvalidArgument("cannot allocate tensor storage"))?;
                        values.resize(span, value);
                        Self::$variant(CpuTensor::storage_node(
                            Storage::new(values.into()), layout, requires_grad, None, Vec::new(),
                        ))
                    }),+
                })
            }
            fn backward_with_cpu(&self, gradient: &Self, retain_graph: bool) -> Result<()> {
                match (self, gradient) {
                    $((Self::$variant(output), Self::$variant(input)) =>
                        output.backward_with_retention(&input.data(), retain_graph),)+
                    _ => unreachable!("gradient was converted to the output device and dtype"),
                }
            }

            fn cat_cpu(tensors: &[Self], axis: usize, layout: Layout, dtype: DType) -> Result<Self> {
                match dtype {
                    $(DType::$variant => {
                        let inputs = tensors.iter().map(|tensor| match tensor.to_dtype(dtype)? {
                            Self::$variant(value) => Ok(value),
                            _ => unreachable!("inputs converted to the common CPU dtype"),
                        }).collect::<Result<Vec<_>>>()?;
                        CpuTensor::cat_in_layout(&inputs, axis, layout).map(Self::from)
                    }),+
                }
            }

            fn write_selection(
                &self, source: &Self, writes: IndexWrites, operation: Write, saved: Vec<SavedVersion>, output: Layout,
            ) -> Result<Self> {
                match (self, source) {
                    $((Self::$variant(input), Self::$variant(source)) =>
                        Ok(input.write_positions(source, writes, operation, saved, output).into()),)+
                    _ => unreachable!("validated same CPU dtype before indexed write"),
                }
            }

            fn write_indices_cpu_(&self, source: &Self, positions: &[usize], accumulate: bool) -> Result<()> {
                match (self, source) {
                    $((Self::$variant(input), Self::$variant(source)) =>
                        input.write_indexed_(source, positions, accumulate),)+
                    _ => unreachable!("validated same CPU dtype before indexed write"),
                }
            }

            fn reduce_indices_cpu(
                &self, source: &Self, reducer: super::indexed_reduce::Reducer,
                positions: super::indexed_reduce::ReductionPositions,
                backward: super::indexed_reduce::ReductionBackward, saved: [SavedVersion; 3],
            ) -> Self {
                match (self, source) {
                    $((Self::$variant(input), Self::$variant(source)) =>
                        input.reduce_indexed(source, reducer, positions, backward, saved).into(),)+
                    _ => unreachable!("validated CPU reduction dtypes"),
                }
            }

            fn reduce_indices_cpu_(
                &self, source: &Self, reducer: super::indexed_reduce::Reducer,
                positions: super::indexed_reduce::ReductionPositions,
            ) -> Result<()> {
                match (self, source) {
                    $((Self::$variant(input), Self::$variant(source)) =>
                        input.reduce_indexed_(source, reducer, positions),)+
                    _ => unreachable!("validated CPU reduction dtypes"),
                }
            }

            fn where_cpu(
                &self, other: &Self, layout: Layout, mask: super::mask::Mask<'_>, version: SavedVersion,
            ) -> Self {
                match (self, other) {
                    $((Self::$variant(left), Self::$variant(right)) =>
                        CpuTensor::choose(left, right, layout, mask, Some(version)).into(),)+
                    _ => unreachable!("branches converted to the common CPU dtype"),
                }
            }

            fn predicate_cpu(&self, other: &Self, layout: Layout, op: Predicate) -> Self {
                match (self, other) {
                    $((Self::$variant(left), Self::$variant(right)) =>
                        Self::Bool(left.compare_cpu(right, layout, op)),)+
                    _ => unreachable!("converted comparison arguments to the common CPU dtype"),
                }
            }

            fn bitwise_binary_cpu(&self, other: &Self, layout: Layout, op: Bitwise) -> Self {
                match (self, other) {
                    $((Self::$variant(left), Self::$variant(right)) =>
                        Self::$variant(left.bitwise_cpu(right, layout, op)),)+
                    _ => unreachable!("converted bitwise arguments to the common CPU dtype"),
                }
            }

            fn copy_cpu_(&self, source: &Self) -> Result<()> {
                match (self, source) {
                    $((Self::$variant(left), Self::$variant(right)) => left.copy_(right),)+
                    _ => unreachable!("converted the result to the destination CPU dtype"),
                }
            }

            fn with_cpu_history(&self, history: &Self, error: Option<&'static str>) -> Self {
                match (self, history) {
                    $((Self::$variant(base), Self::$variant(history)) => {
                        let edge = match error {
                            Some(error) => super::Edge::unsupported(history, error),
                            None => super::Edge::new(history, |gradient| gradient.to_vec()),
                        };
                        Self::$variant(CpuTensor::storage_node(
                            base.0.storage.clone(), base.0.layout.clone(), true, None, vec![edge],
                        ))
                    },)+
                    _ => unreachable!("history uses the same CPU dtype and shape as the base"),
                }
            }

            fn masked_scatter_cpu_(
                &self, source: &Self, positions: Vec<usize>,
            ) -> Result<()> {
                match (self, source) {
                    $((Self::$variant(input), Self::$variant(source)) =>
                        input.scatter_mask_(source, positions),)+
                    _ => unreachable!("validated same CPU dtype before masked scatter"),
                }
            }

        }
    };
}

macro_rules! with_tensor {
    ($tensor:expr, |$inner:ident| $body:expr) => {
        with_tensor!($tensor, |$inner| $body, meta | $inner | $body)
    };
    ($tensor:expr, |$inner:ident| $body:expr, meta |$meta:ident| $meta_body:expr) => {
        match $tensor {
            TypedTensor::Bool($inner) => $body,
            TypedTensor::U8($inner) => $body,
            TypedTensor::I8($inner) => $body,
            TypedTensor::I16($inner) => $body,
            TypedTensor::I32($inner) => $body,
            TypedTensor::I64($inner) => $body,
            TypedTensor::F16($inner) => $body,
            TypedTensor::BF16($inner) => $body,
            TypedTensor::F32($inner) => $body,
            TypedTensor::F64($inner) => $body,
            TypedTensor::C32($inner) => $body,
            TypedTensor::C64($inner) => $body,
            TypedTensor::C128($inner) => $body,
            TypedTensor::Meta($meta) => $meta_body,
        }
    };
}

mod advanced_index;
mod arithmetic;
mod blas;
mod compare;
mod gradient;
mod indexed_reduce;
mod mask;
mod mutation;
mod norm;
mod order;
mod output;
mod power;
mod quantile;
mod reduction;
mod scan;
mod selection;
mod unary;
mod views;

pub(super) use gradient::GradientHistory;

typed_variants!(
    Bool => bool, U8 => u8, I8 => i8, I16 => i16, I32 => i32, I64 => i64,
    F16 => Float16, BF16 => BFloat16, F32 => f32, F64 => f64,
    C32 => ComplexFloat16, C64 => Complex32, C128 => Complex64,
);

impl From<MetaTensor> for TypedTensor {
    fn from(tensor: MetaTensor) -> Self {
        Self::Meta(tensor)
    }
}

impl TypedTensor {
    pub fn new<T: TensorElement>(data: Vec<T>, shape: &[usize], requires_grad: bool) -> Result<Self>
    where
        Self: From<CpuTensor<T>>,
    {
        Ok(CpuTensor::new(data, shape, requires_grad)?.into())
    }

    /// Allocates a tensor with contiguous strides. CPU storage is initialized to zero.
    pub fn empty(
        shape: &[usize],
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        Self::zeros(shape, dtype, device, requires_grad)
    }

    /// Allocates a tensor with explicit strides. CPU storage is initialized to zero.
    pub fn empty_strided(
        shape: &[usize],
        strides: &[usize],
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        check_length(shape.len(), strides.len())?;
        let len = numel(shape)?;
        let span = strided_span(shape, strides, 0, len)?;
        let layout = Layout::strided(shape.to_vec(), strides.to_vec(), 0, len);
        Self::allocate(
            layout,
            span,
            dtype,
            device,
            ScalarValue::Integer(0),
            requires_grad,
        )
    }

    pub fn zeros(
        shape: &[usize],
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        Self::full(shape, ScalarValue::Integer(0), dtype, device, requires_grad)
    }

    pub fn ones(
        shape: &[usize],
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        Self::full(shape, ScalarValue::Integer(1), dtype, device, requires_grad)
    }

    pub fn full(
        shape: &[usize],
        value: ScalarValue,
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        let len = numel(shape)?;
        let layout = Layout::dense(shape.to_vec(), len);
        Self::allocate(layout, len, dtype, device, value, requires_grad)
    }

    /// Allocates independent storage using the dense stride order of the source.
    pub fn full_like(
        &self,
        value: ScalarValue,
        dtype: DType,
        device: Device,
        requires_grad: bool,
    ) -> Result<Self> {
        let layout = self.layout().preserved_dense();
        Self::allocate(layout, self.numel(), dtype, device, value, requires_grad)
    }

    pub fn device(&self) -> Device {
        if self.is_meta() {
            Device::Meta
        } else {
            Device::Cpu
        }
    }

    pub fn is_meta(&self) -> bool {
        matches!(self, Self::Meta(_))
    }

    /// Changes devices, preserving shape and dense stride order.
    pub fn to_device(&self, device: Device) -> Result<Self> {
        self.to_device_dtype(device, self.dtype())
    }

    /// Converts the device and dtype in a single operation.
    pub fn to_device_dtype(&self, device: Device, dtype: DType) -> Result<Self> {
        if self.device() == device {
            return self.to_dtype(dtype);
        }
        match device {
            Device::Cpu => Err(Error::NoData),
            Device::Meta => {
                Ok(MetaTensor::from_cpu(self.layout(), dtype, self.requires_grad()).into())
            }
            _ => Err(Error::UnsupportedDevice(device)),
        }
    }

    pub(super) fn layout(&self) -> &Layout {
        with_tensor!(self, |input| &input.0.layout, meta | input | input.layout())
    }

    pub(super) fn saved_version(&self) -> SavedVersion {
        with_tensor!(
            self,
            |input| SavedVersion::new(&input.0.storage),
            meta | input | input.saved_version()
        )
    }

    fn common_device(&self, other: &Self, allow_cpu_scalar: bool) -> Result<Device> {
        let (left, right) = (self.device(), other.device());
        if left == right {
            return Ok(left);
        }
        if allow_cpu_scalar
            && ((left == Device::Cpu && self.shape().is_empty())
                || (right == Device::Cpu && other.shape().is_empty()))
        {
            return Ok(Device::Meta);
        }
        Err(Error::DeviceMismatch { left, right })
    }

    pub fn dtype(&self) -> DType {
        with_tensor!(self, |input| input.dtype())
    }

    /// Reads the scalar from a tensor with exactly one element.
    pub fn item(&self) -> Result<ScalarValue> {
        check_length(1, self.numel())?;
        with_tensor!(
            self,
            |input| Ok(input.data()[0].to_scalar()),
            meta | _input | Err(Error::NoData)
        )
    }

    pub fn shape(&self) -> &[usize] {
        with_tensor!(self, |input| input.shape())
    }

    pub fn strides(&self) -> &[usize] {
        with_tensor!(self, |input| input.strides())
    }

    pub fn stride(&self, dim: isize) -> Result<usize> {
        Ok(self.strides()[normalize_axis(dim, self.shape().len())?])
    }

    pub fn numel(&self) -> usize {
        with_tensor!(self, |input| input.numel())
    }

    pub fn storage_offset(&self) -> usize {
        with_tensor!(self, |input| input.storage_offset())
    }

    pub fn is_contiguous(&self) -> bool {
        with_tensor!(self, |input| input.is_contiguous())
    }

    pub fn requires_grad(&self) -> bool {
        with_tensor!(self, |input| input.requires_grad())
    }

    pub fn requires_grad_(&self, enabled: bool) -> Result<()> {
        with_tensor!(self, |input| input.requires_grad_(enabled))
    }

    pub fn is_leaf(&self) -> bool {
        with_tensor!(self, |input| input.is_leaf())
    }

    pub fn version(&self) -> u64 {
        with_tensor!(self, |input| input.version())
    }

    /// Returns the accumulated leaf gradient. CPU gradients are returned as a snapshot.
    pub fn grad(&self) -> Option<Self> {
        with_tensor!(
            self,
            |input| input.gradient_snapshot().map(Self::from),
            meta | input | input.grad().map(Self::from)
        )
    }

    pub fn zero_grad(&self) {
        with_tensor!(self, |input| input.zero_grad())
    }

    pub fn is_conj(&self) -> bool {
        with_tensor!(self, |input| input.is_conj())
    }

    pub fn conj(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.conj())).unary_gradient(self, |g| Ok(g.conj()))
    }

    pub fn resolve_conj(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.resolve_conj()))
            .unary_gradient(self, |g| Ok(g.clone()))
    }

    pub fn conj_physical(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.conj_physical()))
    }

    pub fn complex(real: &Self, imag: &Self) -> Result<Self> {
        if real.common_device(imag, true)? == Device::Meta {
            return MetaTensor::complex(real, imag).map(Self::from);
        }
        match (real, imag) {
            (Self::F16(re), Self::F16(im)) => CpuTensor::from_components(re, im).map(Self::C32),
            (Self::F32(re), Self::F32(im)) => CpuTensor::from_components(re, im).map(Self::C64),
            (Self::F64(re), Self::F64(im)) => CpuTensor::from_components(re, im).map(Self::C128),
            _ => Err(Error::InvalidArgument(
                "complex requires both components to have the same dtype (F16, F32, or F64)",
            )),
        }
    }

    pub fn real(&self) -> Result<Self> {
        match self {
            Self::Meta(input) => input.real().map(Self::from),
            Self::C32(input) => input.real().map(Self::from),
            Self::C64(input) => input.real().map(Self::from),
            Self::C128(input) => input.real().map(Self::from),
            _ => Ok(self.clone()),
        }
    }

    pub fn imag(&self) -> Result<Self> {
        match self {
            Self::Meta(input) => input.imag().map(Self::from),
            Self::C32(input) => input.imag().map(Self::from),
            Self::C64(input) => input.imag().map(Self::from),
            Self::C128(input) => input.imag().map(Self::from),
            _ => Err(Error::InvalidArgument("imag requires a complex dtype")),
        }
    }

    pub fn view_as_real(&self) -> Result<Self> {
        match self {
            Self::Meta(input) => input.view_as_real().map(Self::from),
            Self::C32(input) => input.view_as_real().map(Self::from),
            Self::C64(input) => input.view_as_real().map(Self::from),
            Self::C128(input) => input.view_as_real().map(Self::from),
            _ => Err(Error::InvalidArgument(
                "view_as_real requires a complex dtype",
            )),
        }
    }

    pub fn view_as_complex(&self) -> Result<Self> {
        match self {
            Self::Meta(input) => input.view_as_complex().map(Self::from),
            Self::F16(input) => input.view_as_complex().map(Self::from),
            Self::F32(input) => input.view_as_complex().map(Self::from),
            Self::F64(input) => input.view_as_complex().map(Self::from),
            _ => Err(Error::InvalidArgument(
                "view_as_complex requires F16, F32, or F64",
            )),
        }
    }

    pub fn result_type(&self, other: &Self) -> DType {
        self.dtype()
            .result_type(self.shape().len(), other.dtype(), other.shape().len())
    }

    /// Returns the dtype after promotion with a wrapped scalar.
    pub fn result_type_scalar(&self, other: ScalarValue) -> DType {
        self.dtype().result_type(1, other.wrapped_dtype(), 0)
    }

    /// Returns the promoted dtype of two wrapped scalars.
    pub fn result_type_scalars(left: ScalarValue, right: ScalarValue) -> DType {
        left.wrapped_dtype().promote(right.wrapped_dtype())
    }

    pub fn detach(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.detach()))
    }

    pub fn contiguous(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.contiguous()))
            .unary_gradient(self, |g| Ok(g.clone()))
    }

    pub fn clone_tensor(&self) -> Self {
        with_tensor!(self, |input| Self::from(input.clone_tensor()))
    }

    pub fn fill_(&self, value: ScalarValue) -> Result<()> {
        with_tensor!(
            self,
            |input| input.fill_(TensorElement::from_scalar(value)),
            meta | input | input.fill_()
        )
    }

    pub fn zero_(&self) -> Result<()> {
        self.fill_(ScalarValue::Integer(0))
    }

    pub fn backward(&self) -> Result<()> {
        with_tensor!(self, |input| input.backward())
    }

    pub fn backward_with(&self, gradient: &Self) -> Result<()> {
        self.backward_with_retention(Some(gradient), true)
    }

    /// Backpropagates and optionally releases the tensors saved for the backward pass.
    pub fn backward_with_retention(
        &self,
        gradient: Option<&Self>,
        retain_graph: bool,
    ) -> Result<()> {
        let implicit;
        let gradient = if let Some(gradient) = gradient {
            gradient
        } else {
            check_length(1, self.numel())?;
            if self.dtype().is_complex() {
                return Err(Error::InvalidArgument(
                    "complex outputs require an explicit gradient",
                ));
            }
            implicit = Self::ones(self.shape(), self.dtype(), self.device(), false)?;
            &implicit
        };
        self.common_device(gradient, false)?;
        if self.shape() != gradient.shape()
            || self.dtype().is_complex() != gradient.dtype().is_complex()
        {
            return Err(Error::InvalidArgument(
                "gradient shape and real or complex kind must match the output",
            ));
        }
        if let Self::Meta(output) = self {
            return output.backward_with_retention(retain_graph);
        }
        let gradient = no_grad(|| gradient.to_dtype(self.dtype()))?;
        self.backward_with_cpu(&gradient, retain_graph)
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        Ok(self
            .binary(other, Binary::Add)?
            .add_gradient(self, other, ScalarValue::Integer(1)))
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Sub)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Mul)
    }

    pub fn mul_scalar(&self, other: ScalarValue) -> Result<Self> {
        self.mul(&self.wrapped_pointwise_scalar(other)?)
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Div)
    }

    /// Multiplies vectors or matrices, broadcasting leading batch dimensions.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        self.common_device(other, false)?;
        let output = match (self, other) {
            (Self::Meta(_), Self::Meta(_)) => MetaTensor::matmul(self, other).map(Self::from),
            (Self::F16(left), Self::F16(right)) => left.matmul(right).map(Self::from),
            (Self::BF16(left), Self::BF16(right)) => left.matmul(right).map(Self::from),
            (Self::F32(left), Self::F32(right)) => left.matmul(right).map(Self::from),
            (Self::F64(left), Self::F64(right)) => left.matmul(right).map(Self::from),
            (Self::C64(left), Self::C64(right)) => left.matmul(right).map(Self::from),
            (Self::C128(left), Self::C128(right)) => left.matmul(right).map(Self::from),
            (Self::U8(left), Self::U8(right)) => left.integer_matmul(right).map(Self::from),
            (Self::I8(left), Self::I8(right)) => left.integer_matmul(right).map(Self::from),
            (Self::I16(left), Self::I16(right)) => left.integer_matmul(right).map(Self::from),
            (Self::I32(left), Self::I32(right)) => left.integer_matmul(right).map(Self::from),
            (Self::I64(left), Self::I64(right)) => left.integer_matmul(right).map(Self::from),
            _ => Err(Error::InvalidArgument(
                "CPU matmul requires matching supported numeric dtypes",
            )),
        }?;
        Ok(output.matmul_gradient(self, other))
    }

    fn binary(&self, other: &Self, operation: Binary) -> Result<Self> {
        self.binary_with_scalar(other, operation, None)
    }

    fn binary_with_scalar(
        &self,
        other: &Self,
        operation: Binary,
        scalar: Option<ScalarValue>,
    ) -> Result<Self> {
        if operation == Binary::Sub && (self.dtype() == DType::Bool || other.dtype() == DType::Bool)
        {
            return Err(Error::InvalidArgument(
                "subtraction does not support boolean tensors",
            ));
        }
        let mut dtype = self.result_type(other);
        if operation == Binary::Div && !dtype.is_differentiable() {
            dtype = DType::F32;
        }
        if self.common_device(other, true)? == Device::Meta {
            return MetaTensor::binary(self, other, dtype, operation).map(Self::from);
        }
        let left_version = self.saved_version();
        let right_version = other.saved_version();
        let right_scalar = if operation == Binary::Div {
            other.reduced_scalar_precision(dtype, scalar)?
        } else {
            None
        };
        match (self.to_dtype(dtype)?, other.to_dtype(dtype)?) {
            (Self::F16(left), Self::F16(right)) => left
                .binary_saving(
                    &right,
                    operation,
                    &left_version,
                    &right_version,
                    right_scalar,
                )
                .map(Self::from),
            (Self::BF16(left), Self::BF16(right)) => left
                .binary_saving(
                    &right,
                    operation,
                    &left_version,
                    &right_version,
                    right_scalar,
                )
                .map(Self::from),
            (Self::F32(left), Self::F32(right)) => left
                .binary_saving(&right, operation, &left_version, &right_version, None)
                .map(Self::from),
            (Self::F64(left), Self::F64(right)) => left
                .binary_saving(&right, operation, &left_version, &right_version, None)
                .map(Self::from),
            (Self::C32(left), Self::C32(right)) => left
                .binary_saving(&right, operation, &left_version, &right_version, None)
                .map(Self::from),
            (Self::C64(left), Self::C64(right)) => left
                .binary_saving(&right, operation, &left_version, &right_version, None)
                .map(Self::from),
            (Self::C128(left), Self::C128(right)) => left
                .binary_saving(&right, operation, &left_version, &right_version, None)
                .map(Self::from),
            (Self::Bool(left), Self::Bool(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            (Self::U8(left), Self::U8(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            (Self::I8(left), Self::I8(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            (Self::I16(left), Self::I16(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            (Self::I32(left), Self::I32(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            (Self::I64(left), Self::I64(right)) => {
                integer_binary(&left, &right, operation).map(Self::from)
            }
            _ => unreachable!("both operands have the promoted dtype"),
        }
    }

    fn reduced_scalar_precision(
        &self,
        dtype: DType,
        scalar: Option<ScalarValue>,
    ) -> Result<Option<f64>> {
        if matches!(dtype, DType::F16 | DType::BF16) && self.shape().is_empty() {
            let value = scalar.map_or_else(|| self.item(), Ok)?;
            Ok(Some(match value {
                ScalarValue::Float(value) => value,
                value => value.integer() as f64,
            }))
        } else {
            Ok(None)
        }
    }
}

fn integer_binary<T: TensorElement>(
    left: &CpuTensor<T>,
    right: &CpuTensor<T>,
    operation: Binary,
) -> Result<CpuTensor<T>> {
    integer_binary_scaled(left, right, operation, 1)
}

fn integer_binary_scaled<T: TensorElement>(
    left: &CpuTensor<T>,
    right: &CpuTensor<T>,
    operation: Binary,
    alpha: i64,
) -> Result<CpuTensor<T>> {
    let shape = broadcast_shape(left.shape(), right.shape())?;
    let count = numel(&shape)?;
    let layout = Layout::iterator_dense(shape, count, &[&left.0.layout, &right.0.layout]);
    let shape = &layout.shape;
    let mut values = vec![T::ZERO; count];
    if count != 0 {
        let forward = match operation {
            Binary::Add => i64::wrapping_add,
            Binary::Sub => i64::wrapping_sub,
            Binary::Mul => i64::wrapping_mul,
            Binary::Div => unreachable!("true division promotes integers to float"),
        };
        let left_strides = broadcast_strides(left.shape(), shape.len());
        let right_strides = broadcast_strides(right.shape(), shape.len());
        let left: &[T] = &left.data();
        let right: &[T] = &right.data();
        for i in 0..count {
            let a = left[broadcast_index(i, shape, &left_strides)];
            let b = right[broadcast_index(i, shape, &right_strides)];
            let result = forward(
                a.to_scalar().integer(),
                b.to_scalar().integer().wrapping_mul(alpha),
            );
            values[layout.position(i)] = T::from_scalar(ScalarValue::Integer(result));
        }
    }
    Ok(CpuTensor::operation_with_layout(
        values.into(),
        layout,
        Vec::new(),
    ))
}
