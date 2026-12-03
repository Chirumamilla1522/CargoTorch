use std::cell::{OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::rc::Rc;

use crate::{check_length, numel, Error, Result};

mod axis;
mod indexing;
mod layout;
mod matmul;
mod normalization;
pub(crate) mod spatial;

/// A strided CPU F32 tensor. Cloning shares its storage and gradient slot.
#[derive(Clone)]
pub struct Tensor(Rc<Node>);

struct Node {
    storage: Rc<[f32]>,
    layout: layout::Layout,
    row_major: OnceCell<Box<[f32]>>,
    requires_grad: bool,
    edges: Vec<Edge>,
    grad: RefCell<Option<Vec<f32>>>,
}

type Pullback = Box<dyn Fn(&[f32]) -> Vec<f32>>;

struct Edge {
    input: Tensor,
    pullback: Pullback,
}

impl Edge {
    fn new(input: &Tensor, pullback: impl Fn(&[f32]) -> Vec<f32> + 'static) -> Self {
        Self {
            input: input.clone(),
            pullback: Box::new(pullback),
        }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Tensor")
            .field("shape", &self.shape())
            .field("data", &self.data())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: &[usize], requires_grad: bool) -> Result<Self> {
        check_length(numel(shape)?, data.len())?;
        Ok(Self::node(
            data.into(),
            shape.to_vec(),
            requires_grad,
            Vec::new(),
        ))
    }

    pub fn scalar(value: f32, requires_grad: bool) -> Self {
        Self::node(Rc::from([value]), Vec::new(), requires_grad, Vec::new())
    }

    fn node(data: Rc<[f32]>, shape: Vec<usize>, requires_grad: bool, edges: Vec<Edge>) -> Self {
        let layout = layout::Layout::dense(shape, data.len());
        Self::storage_node(data, layout, requires_grad, edges)
    }

    fn storage_node(
        storage: Rc<[f32]>,
        layout: layout::Layout,
        requires_grad: bool,
        edges: Vec<Edge>,
    ) -> Self {
        Self(Rc::new(Node {
            storage,
            layout,
            row_major: OnceCell::new(),
            requires_grad,
            edges,
            grad: RefCell::new(None),
        }))
    }

    fn operation(data: Rc<[f32]>, shape: Vec<usize>, mut edges: Vec<Edge>) -> Self {
        edges.retain(|edge| edge.input.requires_grad());
        Self::node(data, shape, !edges.is_empty(), edges)
    }

    /// Returns values in logical row-major order, copying a strided view on first access.
    pub fn data(&self) -> &[f32] {
        let layout = &self.0.layout;
        if layout.len == 0 {
            return &[];
        }
        if layout.contiguous {
            return &self.0.storage[layout.offset..layout.offset + layout.len];
        }
        self.0
            .row_major
            .get_or_init(|| self.strided_values().collect())
    }

    fn strided_values(&self) -> impl Iterator<Item = f32> + '_ {
        let layout = &self.0.layout;
        (0..layout.len).map(|index| self.0.storage[layout.position(index)])
    }

    pub fn shape(&self) -> &[usize] {
        &self.0.layout.shape
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    pub fn is_leaf(&self) -> bool {
        self.0.edges.is_empty()
    }

    pub(crate) fn id(&self) -> *const () {
        Rc::as_ptr(&self.0).cast()
    }

    /// Returns the accumulated leaf gradient in row-major order.
    pub fn grad(&self) -> Option<Vec<f32>> {
        self.0.grad.borrow().clone()
    }

    pub fn zero_grad(&self) {
        self.0.grad.replace(None);
    }

    pub(crate) fn with_updated_data(&self, data: Vec<f32>, gradient: Vec<f32>) -> Self {
        debug_assert!(self.is_leaf() && self.requires_grad());
        debug_assert_eq!(data.len(), self.data().len());
        debug_assert_eq!(gradient.len(), data.len());
        let parameter = Self::node(data.into(), self.shape().to_vec(), true, Vec::new());
        parameter.0.grad.replace(Some(gradient));
        parameter
    }

    pub fn detach(&self) -> Self {
        Self::storage_node(
            self.0.storage.clone(),
            self.0.layout.clone(),
            false,
            Vec::new(),
        )
    }

    /// Seeds a tensor with exactly one element with a gradient of 1.
    pub fn backward(&self) -> Result<()> {
        self.backward_with(&[1.0])
    }

    /// Backpropagates a row-major gradient with one value per output element.
    /// The graph remains available for repeated passes, which accumulate leaf gradients.
    pub fn backward_with(&self, gradient: &[f32]) -> Result<()> {
        if !self.requires_grad() {
            return Err(Error::InvalidArgument("backward requires a tracked tensor"));
        }
        check_length(self.numel(), gradient.len())?;

        let mut order = Vec::new();
        let mut visited = HashSet::new();
        let mut pending = vec![(self, false)];
        while let Some((tensor, ready)) = pending.pop() {
            if ready {
                order.push(tensor);
            } else if visited.insert(tensor.id()) {
                pending.push((tensor, true));
                pending.extend(tensor.0.edges.iter().map(|edge| (&edge.input, false)));
            }
        }

        let mut gradients = HashMap::from([(self.id(), gradient.to_vec())]);
        for tensor in order.into_iter().rev() {
            let gradient = gradients
                .remove(&tensor.id())
                .expect("each reachable tensor receives a gradient");
            if tensor.is_leaf() {
                let mut stored = tensor.0.grad.borrow_mut();
                accumulate(
                    stored.get_or_insert_with(|| vec![0.0; gradient.len()]),
                    &gradient,
                );
            }
            for edge in &tensor.0.edges {
                let contribution = (edge.pullback)(&gradient);
                let entry = gradients
                    .entry(edge.input.id())
                    .or_insert_with(|| vec![0.0; contribution.len()]);
                accumulate(entry, &contribution);
            }
        }
        Ok(())
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.binary(other, |left, right| left + right, |_, _| 1.0, |_, _| 1.0)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.binary(other, |left, right| left - right, |_, _| 1.0, |_, _| -1.0)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.binary(
            other,
            |left, right| left * right,
            |_, right| right,
            |left, _| left,
        )
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        self.binary(
            other,
            |left, right| left / right,
            |_, right| 1.0 / right,
            |left, right| -(left / right) / right,
        )
    }

    pub fn exp(&self) -> Self {
        self.unary(f32::exp, |_, output| output)
    }

    pub fn log(&self) -> Self {
        self.unary(f32::ln, |input, _| 1.0 / input)
    }

    pub fn sigmoid(&self) -> Self {
        self.unary(
            |input| 1.0 / (1.0 + (-input).exp()),
            |_, output| output * (1.0 - output),
        )
    }

    pub fn tanh(&self) -> Self {
        self.unary(f32::tanh, |_, output| 1.0 - output * output)
    }

    /// Gaussian error linear unit using the tanh approximation.
    pub fn gelu_tanh(&self) -> Self {
        const SCALE: f32 = 0.797_884_6;
        const COEFFICIENT: f32 = 0.044_715;
        fn tanh_value(value: f32) -> f32 {
            (SCALE * (value + COEFFICIENT * value.powi(3))).tanh()
        }
        self.unary(
            |value| 0.5 * value * (1.0 + tanh_value(value)),
            |value, _| {
                let tanh = tanh_value(value);
                let slope = SCALE * (1.0 + 3.0 * COEFFICIENT * value * value);
                0.5 * (1.0 + tanh) + 0.5 * value * (1.0 - tanh * tanh) * slope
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
        for &index in indices {
            let start = index * width;
            values.extend_from_slice(&self.data()[start..start + width]);
        }
        let size = self.data().len();
        let indices = indices.to_vec();
        let edge = Edge::new(self, move |upstream| {
            let mut grad = vec![0.0; size];
            if width != 0 {
                for (&index, row) in indices.iter().zip(upstream.chunks_exact(width)) {
                    if Some(index) != padding_idx {
                        let start = index * width;
                        accumulate(&mut grad[start..start + width], row);
                    }
                }
            }
            grad
        });
        Ok(Self::operation(values.into(), shape, vec![edge]))
    }

    fn unary(&self, forward: fn(f32) -> f32, derivative: fn(f32, f32) -> f32) -> Self {
        let values: Vec<_> = self.data().iter().copied().map(forward).collect();
        let values: Rc<[f32]> = values.into();
        let input = self.clone();
        let output = values.clone();
        let edge = Edge::new(self, move |gradient| {
            input
                .data()
                .iter()
                .zip(output.iter())
                .zip(gradient)
                .map(|((&input, &output), &grad)| grad * derivative(input, output))
                .collect()
        });
        Self::operation(values, self.shape().to_vec(), vec![edge])
    }

    fn binary(
        &self,
        other: &Self,
        forward: fn(f32, f32) -> f32,
        grad_left: fn(f32, f32) -> f32,
        grad_right: fn(f32, f32) -> f32,
    ) -> Result<Self> {
        let shape = broadcast_shape(self.shape(), other.shape())?;
        let count = numel(&shape)?;
        let mut values = Vec::with_capacity(count);
        let mut left_terms = self.requires_grad().then(|| Vec::with_capacity(count));
        let mut right_terms = other.requires_grad().then(|| Vec::with_capacity(count));

        if count != 0 {
            let left_strides = broadcast_strides(self.shape(), shape.len());
            let right_strides = broadcast_strides(other.shape(), shape.len());
            let left_data = self.data();
            let right_data = other.data();
            for index in 0..count {
                let left_index = broadcast_index(index, &shape, &left_strides);
                let right_index = broadcast_index(index, &shape, &right_strides);
                let left = left_data[left_index];
                let right = right_data[right_index];
                values.push(forward(left, right));
                if let Some(terms) = &mut left_terms {
                    terms.push((left_index, grad_left(left, right)));
                }
                if let Some(terms) = &mut right_terms {
                    terms.push((right_index, grad_right(left, right)));
                }
            }
        }

        let edges = [(self, left_terms), (other, right_terms)]
            .into_iter()
            .filter_map(|(input, terms)| {
                terms.map(|terms| {
                    let size = input.data().len();
                    Edge::new(input, move |gradient| {
                        let mut result = vec![0.0; size];
                        for (&(index, factor), &value) in terms.iter().zip(gradient) {
                            result[index] += factor * value;
                        }
                        result
                    })
                })
            })
            .collect();
        Ok(Self::operation(values.into(), shape, edges))
    }

    pub fn relu(&self) -> Self {
        let values: Vec<_> = self
            .data()
            .iter()
            .map(|&value| if value < 0.0 { 0.0 } else { value })
            .collect();
        let input = self.clone();
        let edge = Edge::new(self, move |gradient| {
            input
                .data()
                .iter()
                .zip(gradient)
                .map(|(&value, &grad)| if value <= 0.0 { 0.0 } else { grad })
                .collect()
        });
        Self::operation(values.into(), self.shape().to_vec(), vec![edge])
    }

    pub fn sum(&self) -> Self {
        self.reduce(self.data().iter().sum(), 1.0)
    }

    pub fn mean(&self) -> Self {
        let count = self.data().len() as f32;
        self.reduce(self.data().iter().sum::<f32>() / count, 1.0 / count)
    }

    fn reduce(&self, value: f32, factor: f32) -> Self {
        let size = self.data().len();
        let edge = Edge::new(self, move |gradient| vec![gradient[0] * factor; size]);
        Self::operation(Rc::from([value]), Vec::new(), vec![edge])
    }

    pub fn transpose2d(&self) -> Result<Self> {
        if self.shape().len() != 2 {
            return Err(Error::InvalidArgument(
                "transpose2d expects a rank-2 tensor",
            ));
        }
        self.permute(&[1, 0])
    }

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

        let mut loss = 0.0;
        let mut derivatives = Vec::with_capacity(self.data().len());
        for (index, &label) in targets.iter().enumerate() {
            let start = index * classes;
            let row = &self.data()[start..start + classes];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exponents = row.iter().map(|&value| (value - max).exp());
            let normalizer: f32 = exponents.clone().sum();
            loss += (max - row[label]) + normalizer.ln();
            derivatives.extend(exponents.map(|value| value / normalizer));
            derivatives[start + label] -= 1.0;
        }

        let count = batch as f32;
        let edge = Edge::new(self, move |gradient| {
            derivatives
                .iter()
                .map(|&value| value * (gradient[0] / count))
                .collect()
        });
        Ok(Self::operation(
            Rc::from([loss / count]),
            Vec::new(),
            vec![edge],
        ))
    }
}

fn accumulate(target: &mut [f32], source: &[f32]) {
    debug_assert_eq!(target.len(), source.len());
    for (target, source) in target.iter_mut().zip(source) {
        *target += source;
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

fn transpose(values: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut result = vec![0.0; values.len()];
    if !values.is_empty() {
        for row in 0..rows {
            for column in 0..columns {
                result[column * rows + row] = values[row * columns + column];
            }
        }
    }
    result
}
