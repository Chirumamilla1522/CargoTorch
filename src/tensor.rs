use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::{
    check_length, is_grad_enabled, numel, DType, Device, Error, FloatElement, FloatMath,
    NumericElement, NumericMath, Result, TensorElement,
};

mod arithmetic;
mod autograd;
mod axis;
mod compare;
mod complex;
mod concatenate;
mod indexed_reduce;
mod indexing;
mod inplace;
mod layout;
mod mask;
mod matmul;
mod meta;
mod moments;
mod norm;
mod normalization;
mod order;
mod power;
mod quantile;
mod reduction;
mod scan;
mod selection;
pub(crate) mod spatial;
mod storage;
mod transcendental;
mod typed;
mod unary;
mod views;

pub use arithmetic::DivisionRounding;
use autograd::{BackwardNode, Edge};
pub use indexed_reduce::IndexedReduction;
pub use meta::MetaTensor;
pub use quantile::QuantileInterpolation;
pub use storage::TensorData;
use storage::{SavedVersion, Storage};
pub use typed::TypedTensor;

/// The default single-precision CPU tensor.
pub type Tensor = CpuTensor<f32>;

/// A strided CPU tensor. Cloning shares its storage and gradient slot.
#[derive(Clone)]
pub struct CpuTensor<T: TensorElement>(Rc<Node<T>>);

struct Node<T: TensorElement> {
    storage: Rc<Storage<T>>,
    layout: layout::Layout,
    row_major: RefCell<Option<RowMajorCache<T>>>,
    requires_grad: Cell<bool>,
    view: Option<View>,
    edges: Vec<Edge<T>>,
    grad: Rc<RefCell<Option<LeafGradient<T>>>>,
    leaf_shape: Rc<autograd::LeafShape>,
    transposed_leaf: bool,
    derivative: RefCell<Option<typed::GradientHistory>>,
}

struct LeafGradient<T> {
    layout: layout::Layout,
    values: Vec<T>,
}

struct View {
    source: Rc<dyn BackwardNode>,
    no_grad_version: Option<SavedVersion>,
}

struct RowMajorCache<T> {
    version: u64,
    values: Rc<[T]>,
}

type BinaryKernel<T> = fn(T, T) -> T;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
}

impl Binary {
    fn kernels<T: NumericMath>(self) -> (BinaryKernel<T>, BinaryKernel<T>, BinaryKernel<T>) {
        match self {
            Self::Add => (|a, b| a + b, |_, _| T::ONE, |_, _| T::ONE),
            Self::Sub => (|a, b| a - b, |_, _| T::ONE, |_, _| -T::ONE),
            Self::Mul => (|a, b| a * b, |_, b| b.conjugate(), |a, _| a.conjugate()),
            Self::Div => (
                |a, b| a / b,
                |_, b| T::ONE / b.conjugate(),
                |a, b| (-(a / b) / b).conjugate(),
            ),
        }
    }
}

impl<T: TensorElement> fmt::Debug for CpuTensor<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .field("data", &self.data())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub fn new(data: Vec<T>, shape: &[usize], requires_grad: bool) -> Result<Self> {
        check_grad_dtype::<T>(requires_grad)?;
        check_length(numel(shape)?, data.len())?;
        Ok(Self::node(
            data.into(),
            shape.to_vec(),
            requires_grad,
            Vec::new(),
        ))
    }

    pub fn dtype(&self) -> DType {
        T::DTYPE
    }

    pub fn device(&self) -> Device {
        Device::Cpu
    }

    fn node(data: Rc<[T]>, shape: Vec<usize>, requires_grad: bool, edges: Vec<Edge<T>>) -> Self {
        let layout = layout::Layout::dense(shape, data.len());
        Self::storage_node(Storage::new(data), layout, requires_grad, None, edges)
    }

    fn storage_node(
        storage: Rc<Storage<T>>,
        layout: layout::Layout,
        requires_grad: bool,
        view: Option<View>,
        edges: Vec<Edge<T>>,
    ) -> Self {
        Self(Rc::new(Node {
            storage,
            layout,
            row_major: RefCell::new(None),
            requires_grad: Cell::new(requires_grad),
            view,
            edges,
            grad: Rc::default(),
            leaf_shape: Rc::default(),
            transposed_leaf: false,
            derivative: RefCell::new(None),
        }))
    }

    fn operation(data: Rc<[T]>, shape: Vec<usize>, edges: Vec<Edge<T>>) -> Self {
        let layout = layout::Layout::dense(shape, data.len());
        Self::operation_with_layout(data, layout, edges)
    }

    fn operation_with_layout(
        data: Rc<[T]>,
        layout: layout::Layout,
        mut edges: Vec<Edge<T>>,
    ) -> Self {
        if is_grad_enabled() {
            edges.retain(Edge::is_tracked);
        } else {
            edges.clear();
        }
        Self::storage_node(Storage::new(data), layout, !edges.is_empty(), None, edges)
    }

    fn operation_saving_output(data: Rc<[T]>, shape: Vec<usize>, edge: Edge<T>) -> Self {
        Self::operation_saving_output_edges(data, shape, vec![edge])
    }

    fn operation_saving_output_edges(
        data: Rc<[T]>,
        shape: Vec<usize>,
        edges: Vec<Edge<T>>,
    ) -> Self {
        let layout = layout::Layout::dense(shape, data.len());
        Self::operation_saving_output_layout(data, layout, edges)
    }

    fn operation_saving_output_layout(
        data: Rc<[T]>,
        layout: layout::Layout,
        mut edges: Vec<Edge<T>>,
    ) -> Self {
        if !is_grad_enabled() {
            return Self::operation_with_layout(data, layout, Vec::new());
        }
        edges.retain(Edge::is_tracked);
        if edges.is_empty() {
            return Self::operation_with_layout(data, layout, Vec::new());
        }
        let storage = Storage::new(data);
        let version = SavedVersion::new(&storage);
        for edge in &mut edges {
            edge.save_version(version.clone());
        }
        Self::storage_node(storage, layout, true, None, edges)
    }

    /// Returns a snapshot of the current values in logical row-major order.
    /// Strided views materialize their values once per storage version.
    pub fn data(&self) -> TensorData<T> {
        let layout = &self.0.layout;
        if layout.len == 0 {
            return TensorData::new(Rc::from([]), 0..0);
        }
        if layout.contiguous && !layout.has_transform() {
            return TensorData::new(
                self.0.storage.values(),
                layout.offset..layout.offset + layout.len,
            );
        }
        let version = self.version();
        let mut cache = self.0.row_major.borrow_mut();
        if let Some(entry) = cache.as_ref().filter(|entry| entry.version == version) {
            return TensorData::new(entry.values.clone(), 0..layout.len);
        }
        let values: Rc<[T]> = self.copy_strided_values().into();
        *cache = Some(RowMajorCache {
            version,
            values: values.clone(),
        });
        TensorData::new(values, 0..layout.len)
    }

    fn copy_strided_values(&self) -> Vec<T> {
        let layout = &self.0.layout;
        let storage = self.0.storage.values();
        if let &[rows, columns] = layout.shape.as_slice() {
            if layout.strides == [1, rows] && !layout.has_transform() {
                return transpose(
                    &storage[layout.offset..layout.offset + layout.len],
                    columns,
                    rows,
                );
            }
        }
        (0..layout.len)
            .map(|index| layout.logical_value(storage[layout.position(index)]))
            .collect()
    }

    pub fn shape(&self) -> &[usize] {
        &self.0.layout.shape
    }

    pub fn requires_grad(&self) -> bool {
        autograd::tracks_gradients(self.0.as_ref())
    }

    /// Changes whether a leaf accumulates gradients and participates in new graphs.
    pub fn requires_grad_(&self, enabled: bool) -> Result<()> {
        check_grad_dtype::<T>(enabled)?;
        if !self.is_leaf() && !enabled {
            return Err(Error::InvalidArgument(
                "only leaf tensors can disable requires_grad",
            ));
        }
        self.0.requires_grad.set(enabled);
        Ok(())
    }

    pub fn is_leaf(&self) -> bool {
        self.0.edges.is_empty()
    }

    pub(crate) fn id(&self) -> *const () {
        Rc::as_ptr(&self.0).cast()
    }

    /// Returns the accumulated leaf gradient in row-major order.
    pub fn grad(&self) -> Option<Vec<T>> {
        self.0
            .grad
            .borrow()
            .as_ref()
            .map(|gradient| gradient.values.clone())
    }

    fn gradient_snapshot(&self) -> Option<Self> {
        let gradient = self.0.grad.borrow();
        let gradient = gradient.as_ref()?;
        let layout = gradient.layout.clone();
        let mut values = vec![T::ZERO; layout.len];
        for (index, &value) in gradient.values.iter().enumerate() {
            values[layout.position(index)] = value;
        }
        Some(Self::storage_node(
            Storage::new(values.into()),
            layout,
            false,
            None,
            Vec::new(),
        ))
    }

    fn transposed_leaf(&self, layout: layout::Layout) -> Self {
        let mut result = Self::storage_node(self.0.storage.clone(), layout, true, None, Vec::new());
        let node = Rc::get_mut(&mut result.0).expect("new leaf is unique");
        node.grad = self.0.grad.clone();
        node.leaf_shape = self.0.leaf_shape.clone();
        node.leaf_shape.update(&node.layout.shape);
        node.transposed_leaf = true;
        result
    }

    pub(crate) fn has_grad(&self) -> bool {
        self.0.grad.borrow().is_some()
    }

    pub fn zero_grad(&self) {
        self.0.grad.replace(None);
    }

    pub fn detach(&self) -> Self {
        Self::storage_node(
            self.0.storage.clone(),
            self.0.layout.clone(),
            false,
            None,
            Vec::new(),
        )
    }

    /// Seeds a tensor with exactly one element with a gradient of 1.
    pub fn backward(&self) -> Result<()> {
        if T::DTYPE.is_complex() {
            return Err(Error::InvalidArgument(
                "complex outputs require an explicit gradient",
            ));
        }
        self.backward_with(&[T::ONE])
    }

    /// Backpropagates a row-major gradient with one value per output element.
    /// The graph remains available for repeated passes, which accumulate leaf gradients.
    pub fn backward_with(&self, gradient: &[T]) -> Result<()> {
        check_length(self.numel(), gradient.len())?;
        autograd::backward(&self.0, gradient)
    }

    pub fn backward_with_retention(&self, gradient: &[T], retain_graph: bool) -> Result<()> {
        check_length(self.numel(), gradient.len())?;
        autograd::run_backward_with_retention(
            self.0.as_ref(),
            Box::new(gradient.to_vec()),
            retain_graph,
        )
    }

    pub fn transpose2d(&self) -> Result<Self> {
        if self.shape().len() != 2 {
            return Err(Error::InvalidArgument(
                "transpose2d expects a rank-2 tensor",
            ));
        }
        self.permute(&[1, 0])
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub fn scalar(value: T, requires_grad: bool) -> Self {
        Self::node(Rc::from([value]), Vec::new(), requires_grad, Vec::new())
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Add)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Sub)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Mul)
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary(other, Binary::Div)
    }
}

impl<T: FloatElement> CpuTensor<T> {
    pub fn exp(&self) -> Self {
        self.unary_output(T::OpMath::exp, |output, gradient| output * gradient)
    }

    pub fn log(&self) -> Self {
        self.unary_input(T::OpMath::ln, |input| T::OpMath::ONE / input)
    }

    pub fn sigmoid(&self) -> Self {
        self.unary_output(
            |input| T::OpMath::ONE / (T::OpMath::ONE + (-input).exp()),
            |output, gradient| gradient * (output * (T::OpMath::ONE - output)),
        )
    }

    pub fn tanh(&self) -> Self {
        self.unary_output(T::OpMath::tanh, |output, gradient| {
            gradient * (T::OpMath::ONE - output * output)
        })
    }

    /// Gaussian error linear unit using the tanh approximation.
    pub fn gelu_tanh(&self) -> Self {
        let scale = T::OpMath::from_f64(0.797_884_560_802_865_4);
        let coefficient = T::OpMath::from_f64(0.044_715);
        let half = T::OpMath::from_f64(0.5);
        let three = T::OpMath::from_f64(3.0);
        let tanh_value =
            move |value: T::OpMath| (scale * (value + coefficient * value.powi(3))).tanh();
        self.unary_input(
            move |value| half * value * (T::OpMath::ONE + tanh_value(value)),
            move |value| {
                let tanh = tanh_value(value);
                let slope = scale * (T::OpMath::ONE + three * coefficient * value * value);
                half * (T::OpMath::ONE + tanh)
                    + half * value * (T::OpMath::ONE - tanh * tanh) * slope
            },
        )
    }

    /// Looks up rows of this embedding table. The optional padding row is frozen for backward.
    pub fn embedding(
        &self,
        indices: &[usize],
        index_shape: &[usize],
        padding_idx: Option<usize>,
    ) -> Result<Self> {
        let &[rows, width] = self.shape() else {
            return Err(Error::InvalidArgument(
                "embedding weights must have rank two",
            ));
        };
        check_length(numel(index_shape)?, indices.len())?;
        if padding_idx.is_some_and(|index| index >= rows)
            || indices.iter().any(|&index| index >= rows)
        {
            return Err(Error::InvalidArgument("embedding index is out of range"));
        }
        let mut shape = index_shape.to_vec();
        shape.push(width);
        let mut values = Vec::with_capacity(numel(&shape)?);
        if width != 0 && !indices.is_empty() {
            let input: &[T] = &self.data();
            for &index in indices {
                let start = index * width;
                values.extend_from_slice(&input[start..start + width]);
            }
        }
        let size = self.numel();
        let indices = indices.to_vec();
        let edge = Edge::new(self, move |upstream| {
            let mut grad = vec![T::OpMath::ZERO; size];
            if width != 0 {
                for (&index, row) in indices.iter().zip(upstream.chunks_exact(width)) {
                    if Some(index) != padding_idx {
                        let start = index * width;
                        for (total, &value) in grad[start..start + width].iter_mut().zip(row) {
                            *total += value.to_opmath();
                        }
                    }
                }
            }
            grad.into_iter().map(T::from_opmath).collect()
        });
        Ok(Self::operation(values.into(), shape, vec![edge]))
    }

    fn unary_input(
        &self,
        forward: impl Fn(T::OpMath) -> T::OpMath,
        derivative: impl Fn(T::OpMath) -> T::OpMath + 'static,
    ) -> Self {
        let values: Rc<[T]> = self
            .data()
            .iter()
            .map(|&input| T::from_opmath(forward(input.to_opmath())))
            .collect();
        let input = self.clone();
        let edge = Edge::new(self, move |gradient| {
            input
                .data()
                .iter()
                .zip(gradient)
                .map(|(&input, &grad)| {
                    T::from_opmath(grad.to_opmath() * derivative(input.to_opmath()))
                })
                .collect()
        })
        .saving(&[self]);
        Self::operation(values, self.shape().to_vec(), vec![edge])
    }

    fn unary_output(
        &self,
        forward: fn(T::OpMath) -> T::OpMath,
        backward: BinaryKernel<T::OpMath>,
    ) -> Self {
        let values: Rc<[T]> = self
            .data()
            .iter()
            .map(|&input| T::from_opmath(forward(input.to_opmath())))
            .collect();
        let output = values.clone();
        let edge = Edge::new(self, move |gradient| {
            output
                .iter()
                .zip(gradient)
                .map(|(&value, &grad)| {
                    T::from_opmath(backward(value.to_opmath(), grad.to_opmath()))
                })
                .collect()
        });
        Self::operation_saving_output(values, self.shape().to_vec(), edge)
    }
}

impl<T: NumericElement> CpuTensor<T> {
    fn binary(&self, other: &Self, op: Binary) -> Result<Self> {
        self.binary_saving(
            other,
            op,
            &SavedVersion::new(&self.0.storage),
            &SavedVersion::new(&other.0.storage),
            None,
        )
    }

    fn binary_saving(
        &self,
        other: &Self,
        op: Binary,
        left_version: &SavedVersion,
        right_version: &SavedVersion,
        right_scalar: Option<f64>,
    ) -> Result<Self> {
        self.binary_with_scale(other, op, [left_version, right_version], right_scalar, None)
    }

    fn add_scaled(&self, other: &Self, alpha: crate::ScalarValue) -> Result<Self> {
        let versions = [self, other].map(|tensor| SavedVersion::new(&tensor.0.storage));
        self.binary_with_scale(
            other,
            Binary::Add,
            versions.each_ref(),
            None,
            Some(T::OpMath::from_scalar(alpha)),
        )
    }

    fn binary_with_scale(
        &self,
        other: &Self,
        op: Binary,
        versions: [&SavedVersion; 2],
        right_scalar: Option<f64>,
        scale: Option<T::OpMath>,
    ) -> Result<Self> {
        let [left_version, right_version] = versions;
        if T::DTYPE == DType::C32 && op == Binary::Div {
            return Err(Error::InvalidArgument(
                "CPU complex32 division is unsupported",
            ));
        }
        let (forward, grad_left, grad_right) = op.kernels::<T::OpMath>();
        let shape = broadcast_shape(self.shape(), other.shape())?;
        let count = numel(&shape)?;
        let layout =
            layout::Layout::iterator_dense(shape, count, &[&self.0.layout, &other.0.layout]);
        let shape = &layout.shape;
        let mut values = vec![T::ZERO; count];
        let recording = is_grad_enabled();
        let mut left_terms = (recording && self.requires_grad()).then(|| Vec::with_capacity(count));
        let mut right_terms =
            (recording && other.requires_grad()).then(|| Vec::with_capacity(count));
        let right_scalar = right_scalar.map(T::OpMath::from_f64);

        if count != 0 {
            let left_strides = broadcast_strides(self.shape(), shape.len());
            let right_strides = broadcast_strides(other.shape(), shape.len());
            let left_data: &[T] = &self.data();
            let right_data: &[T] = &other.data();
            for index in 0..count {
                let left_index = broadcast_index(index, shape, &left_strides);
                let right_index = broadcast_index(index, shape, &right_strides);
                let left = left_data[left_index].to_opmath();
                let right = right_scalar.unwrap_or_else(|| right_data[right_index].to_opmath());
                let scaled_right = scale.map_or(right, |scale| scale * right);
                values[layout.position(index)] = T::from_opmath(forward(left, scaled_right));
                if let Some(terms) = &mut left_terms {
                    terms.push((left_index, grad_left(left, right)));
                }
                if let Some(terms) = &mut right_terms {
                    terms.push((right_index, grad_right(left, right)));
                }
            }
        }

        let (left_saved, right_saved): (&[&SavedVersion], &[&SavedVersion]) = match op {
            Binary::Add | Binary::Sub => (&[], &[]),
            Binary::Mul => (&[right_version], &[left_version]),
            Binary::Div => (&[right_version], &[left_version, right_version]),
        };
        let edges = [
            (self, left_terms, left_saved, false, None),
            (other, right_terms, right_saved, op == Binary::Sub, scale),
        ]
        .into_iter()
        .filter_map(|(input, terms, saved, negate, scale)| {
            terms.map(|terms| {
                let size = input.numel();
                Edge::new(input, move |gradient| {
                    let mut result = vec![T::OpMath::ZERO; size];
                    for (&(index, factor), &value) in terms.iter().zip(gradient) {
                        let element = match op {
                            Binary::Add => scale.map_or(value, |scale| {
                                T::from_opmath(scale.conjugate() * value.to_opmath())
                            }),
                            Binary::Sub if negate => -value,
                            Binary::Sub => value,
                            _ => T::from_opmath(factor * value.to_opmath()),
                        };
                        result[index] += element.to_opmath();
                    }
                    result.into_iter().map(T::from_opmath).collect()
                })
                .saving_versions(saved)
            })
        })
        .collect();
        Ok(Self::operation_with_layout(values.into(), layout, edges))
    }
}

impl<T: FloatElement> CpuTensor<T> {
    pub fn relu(&self) -> Self {
        self.unary_output(relu_value, |value, grad| {
            if value <= T::OpMath::ZERO {
                T::OpMath::ZERO
            } else {
                grad
            }
        })
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub fn sum(&self) -> Self {
        self.reduce(
            self.data().iter().map(|&value| value.to_opmath()).sum(),
            T::OpMath::ONE,
        )
    }

    pub fn mean(&self) -> Self {
        let count = T::OpMath::from_f64(self.numel() as f64);
        self.reduce(
            self.data()
                .iter()
                .map(|&value| value.to_opmath())
                .sum::<T::OpMath>()
                / count,
            T::OpMath::ONE / count,
        )
    }

    fn reduce(&self, value: T::OpMath, factor: T::OpMath) -> Self {
        let size = self.numel();
        let edge = Edge::new(self, move |gradient| {
            vec![T::from_opmath(gradient[0].to_opmath() * factor); size]
        });
        Self::operation(Rc::from([T::from_opmath(value)]), Vec::new(), vec![edge])
    }
}

impl<T: FloatElement> CpuTensor<T> {
    /// Mean cross-entropy for class-index targets and logits shaped [classes] or [batch, classes].
    pub fn cross_entropy(&self, targets: &[usize]) -> Result<Self> {
        let (batch, classes) = match *self.shape() {
            [classes] => (1, classes),
            [batch, classes] => (batch, classes),
            _ => {
                return Err(Error::InvalidArgument(
                    "cross_entropy expects rank-1 or rank-2 logits",
                ))
            }
        };
        check_length(batch, targets.len())?;
        for (index, &label) in targets.iter().enumerate() {
            if label >= classes {
                return Err(Error::Target {
                    index,
                    label,
                    classes,
                });
            }
        }

        if matches!(T::DTYPE, DType::F16 | DType::BF16) {
            return self.reduced_cross_entropy(targets, classes);
        }

        let mut loss = T::OpMath::ZERO;
        let mut derivatives = Vec::with_capacity(self.numel());
        let data: &[T] = &self.data();
        for (index, &label) in targets.iter().enumerate() {
            let start = index * classes;
            let row = &data[start..start + classes];
            let max = row
                .iter()
                .map(|&v| v.to_opmath())
                .fold(T::OpMath::NEG_INFINITY, T::OpMath::max);
            let exponents = row.iter().map(|&value| (value.to_opmath() - max).exp());
            let normalizer: T::OpMath = exponents.clone().sum();
            loss += (max - row[label].to_opmath()) + normalizer.ln();
            derivatives.extend(exponents.map(|value| value / normalizer));
            derivatives[start + label] -= T::OpMath::ONE;
        }

        let count = T::OpMath::from_f64(batch as f64);
        let edge = Edge::new(self, move |gradient| {
            derivatives
                .iter()
                .map(|&value| T::from_opmath(value * (gradient[0].to_opmath() / count)))
                .collect()
        });
        Ok(Self::operation(
            Rc::from([T::from_opmath(loss / count)]),
            Vec::new(),
            vec![edge],
        ))
    }

    fn reduced_cross_entropy(&self, targets: &[usize], classes: usize) -> Result<Self> {
        let probabilities = self.log_softmax(-1)?;
        let data = probabilities.data();
        let mut sums = [T::ZERO; 8];
        let batch = targets.len();
        let log2 = usize::BITS - batch.saturating_sub(1).leading_zeros();
        let step = (log2 / sums.len() as u32).max(4);
        let mask = (1usize << step) - 1;

        // The CPU negative log-likelihood kernel combines partial sums in
        // the storage dtype, so the order of accumulation affects rounding.
        for (row, &target) in targets.iter().enumerate() {
            sums[0] -= data[row * classes + target];
            for level in 0..sums.len() - 1 {
                if row & (mask << (level as u32 * step)) != 0 {
                    break;
                }
                let value = sums[level];
                sums[level + 1] += value;
                sums[level] = T::ZERO;
            }
        }
        let weight = T::from_f64(batch as f64);
        let loss = sums.into_iter().fold(T::ZERO, |total, sum| total + sum) / weight;
        let size = self.numel();
        let targets = targets.to_vec();
        let edge = Edge::new(&probabilities, move |upstream| {
            let mut gradient = vec![T::ZERO; size];
            let scale = -(upstream[0] / weight);
            for (row, &target) in targets.iter().enumerate() {
                gradient[row * classes + target] = scale;
            }
            gradient
        });
        Ok(Self::operation(Rc::from([loss]), Vec::new(), vec![edge]))
    }
}

fn relu_value<T: FloatMath>(value: T) -> T {
    if value < T::ZERO {
        T::ZERO
    } else {
        value
    }
}

fn accumulate<T: TensorElement>(target: &mut [T], source: &[T]) {
    debug_assert_eq!(target.len(), source.len());
    for (target, source) in target.iter_mut().zip(source) {
        *target = target.accumulate(*source);
    }
}

fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Vec<usize>> {
    let mut shape = vec![1; left.len().max(right.len())];
    for (axis, dim) in shape.iter_mut().rev().enumerate() {
        let left_dim = left.iter().rev().nth(axis).copied().unwrap_or(1);
        let right_dim = right.iter().rev().nth(axis).copied().unwrap_or(1);
        *dim = match (left_dim, right_dim) {
            (1, dim) | (dim, 1) => dim,
            (a, b) if a == b => a,
            _ => {
                return Err(Error::Broadcast {
                    left: left.to_vec(),
                    right: right.to_vec(),
                })
            }
        };
    }
    Ok(shape)
}

fn broadcast_strides(input: &[usize], rank: usize) -> Vec<usize> {
    let mut strides = vec![0; rank];
    let mut stride = 1;
    for (&dim, axis_stride) in input.iter().rev().zip(strides.iter_mut().rev()) {
        if dim > 1 {
            *axis_stride = stride;
        }
        stride *= dim;
    }
    strides
}

fn broadcast_index(mut index: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut offset = 0;
    for (&dim, &stride) in shape.iter().zip(strides).rev() {
        offset += (index % dim) * stride;
        index /= dim;
    }
    offset
}

fn transpose<T: TensorElement>(values: &[T], rows: usize, columns: usize) -> Vec<T> {
    let mut result = vec![T::ZERO; values.len()];
    if !values.is_empty() {
        for row in 0..rows {
            for column in 0..columns {
                result[column * rows + row] = values[row * columns + column];
            }
        }
    }
    result
}

fn check_grad_dtype<T: TensorElement>(requires_grad: bool) -> Result<()> {
    check_requires_grad(T::DTYPE, requires_grad)
}

fn check_requires_grad(dtype: DType, requires_grad: bool) -> Result<()> {
    if requires_grad && !dtype.is_differentiable() {
        return Err(Error::InvalidArgument(
            "only floating-point or complex tensors can require gradients",
        ));
    }
    Ok(())
}
