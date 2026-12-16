use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::{enable_grad, Error, Result, ScalarValue};

use super::{selection::signed_sizes, TypedTensor};
use crate::tensor::{autograd::BackwardNode, axis::axis_mask, SavedVersion};

type Pullback = Box<dyn Fn(&TypedTensor) -> Result<TypedTensor>>;
pub(in crate::tensor) type GradientHistory = Rc<Vec<GradientEdge>>;

pub(in crate::tensor) struct GradientEdge {
    input: TypedTensor,
    saved: Option<SavedVersion>,
    apply: Pullback,
}

impl GradientEdge {
    fn new(
        input: &TypedTensor,
        pullback: impl Fn(&TypedTensor) -> Result<TypedTensor> + 'static,
    ) -> Self {
        Self {
            input: input.clone(),
            saved: None,
            apply: Box::new(pullback),
        }
    }

    fn saving(mut self, tensor: &TypedTensor) -> Self {
        self.saved = Some(tensor.saved_version());
        self
    }
}

impl TypedTensor {
    pub fn is_view_of(&self, base: &Self) -> bool {
        if !self.shares_storage(base) {
            return false;
        }
        let root = with_tensor!(
            self,
            |tensor| {
                let mut root = tensor.0.view_source();
                while let Some(parent) = root.and_then(BackwardNode::view_source) {
                    root = Some(parent);
                }
                root.map(BackwardNode::id)
            },
            meta | tensor | tensor.view_base_id()
        );
        root == Some(graph_id(base))
    }

    /// Computes a vector–Jacobian product and records it as a differentiable tensor.
    /// The result may be used in a subsequent gradient calculation.
    pub fn gradient_with_graph(&self, input: &Self, seed: Option<&Self>) -> Result<Self> {
        self.common_device(input, false)?;
        if !self.requires_grad() || !input.requires_grad() {
            return Err(Error::InvalidArgument(
                "higher-order gradients require tracked tensors",
            ));
        }
        enable_grad(|| {
            let implicit;
            let seed = if let Some(seed) = seed {
                self.common_device(seed, false)?;
                if seed.shape() != self.shape()
                    || seed.dtype().is_complex() != self.dtype().is_complex()
                {
                    return Err(Error::InvalidArgument(
                        "gradient shape and real or complex kind must match the output",
                    ));
                }
                seed
            } else {
                if self.numel() != 1 || self.dtype().is_complex() {
                    return Err(Error::InvalidArgument(
                        "an explicit gradient is required for this output",
                    ));
                }
                implicit = Self::ones(self.shape(), self.dtype(), self.device(), false)?;
                &implicit
            };
            let target = graph_id(input);
            let mut order = Vec::new();
            let mut visited = HashSet::new();
            let mut pending = vec![(self.clone(), false)];
            while let Some((tensor, ready)) = pending.pop() {
                let id = graph_id(&tensor);
                if id == target || tensor.is_leaf() {
                    continue;
                }
                if ready {
                    order.push(tensor);
                } else if visited.insert(id) {
                    let history = tensor.gradient_history()?;
                    pending.push((tensor, true));
                    pending.extend(history.iter().map(|edge| (edge.input.clone(), false)));
                }
            }
            let mut gradients = HashMap::from([(graph_id(self), seed.to_dtype(self.dtype())?)]);
            for tensor in order.into_iter().rev() {
                let Some(gradient) = gradients.remove(&graph_id(&tensor)) else {
                    continue;
                };
                for edge in tensor.gradient_history()?.iter() {
                    if let Some(saved) = &edge.saved {
                        saved.check()?;
                    }
                    let value = (edge.apply)(&gradient)?.to_dtype(edge.input.dtype())?;
                    let id = graph_id(&edge.input);
                    let value = match gradients.remove(&id) {
                        Some(previous) => previous.add(&value)?,
                        None => value,
                    };
                    gradients.insert(id, value);
                }
            }
            gradients.remove(&target).ok_or(Error::InvalidArgument(
                "input was not used in the differentiated graph",
            ))
        })
    }

    fn gradient_history(&self) -> Result<GradientHistory> {
        with_tensor!(
            self,
            |tensor| if tensor.0.saved_were_released() {
                Err(Error::InvalidArgument(crate::tensor::autograd::FREED_GRAPH))
            } else {
                tensor
                    .0
                    .derivative
                    .borrow()
                    .clone()
                    .ok_or(Error::InvalidArgument(
                        "higher-order gradients are unsupported for an operation in this graph",
                    ))
            },
            meta | tensor | tensor.gradient_history()
        )
    }

    fn record_gradient(self, edges: impl IntoIterator<Item = GradientEdge>) -> Self {
        if self.requires_grad() {
            let edges: Vec<_> = edges
                .into_iter()
                .filter(|edge| edge.input.requires_grad())
                .collect();
            let edges = Rc::new(edges);
            with_tensor!(
                &self,
                |tensor| {
                    tensor.0.derivative.replace(Some(edges));
                },
                meta | tensor | tensor.record_gradient(edges)
            );
        }
        self
    }

    pub(super) fn unary_gradient(
        self,
        input: &Self,
        pullback: impl Fn(&Self) -> Result<Self> + 'static,
    ) -> Self {
        if graph_id(&self) == graph_id(input) {
            return self;
        }
        self.record_gradient([GradientEdge::new(input, pullback)])
    }

    pub(super) fn reshape_gradient(self, input: &Self) -> Self {
        let shape = input.shape().to_vec();
        self.unary_gradient(input, move |g| g.reshape(&shape))
    }

    pub(super) fn add_gradient(self, left: &Self, right: &Self, alpha: ScalarValue) -> Self {
        if !self.requires_grad() {
            return self;
        }
        let left_shape = left.shape().to_vec();
        let right_shape = right.shape().to_vec();
        let alpha = match alpha {
            ScalarValue::Complex { re, im } => ScalarValue::Complex { re, im: -im },
            alpha => alpha,
        };
        self.record_gradient([
            GradientEdge::new(left, move |g| g.sum_to_size(&left_shape)),
            GradientEdge::new(right, move |g| {
                let reduced = g.sum_to_size(&right_shape)?;
                if alpha == ScalarValue::Integer(1) {
                    return Ok(reduced);
                }
                let zero = Self::zeros(&[], reduced.dtype(), reduced.device(), false)?;
                zero.add_scaled(&reduced, alpha)
            }),
        ])
    }

    pub(super) fn matmul_gradient(self, left: &Self, right: &Self) -> Self {
        if !self.requires_grad() {
            return self;
        }
        let left_vector = left.shape().len() == 1;
        let right_vector = right.shape().len() == 1;
        if left_vector && right.shape().len() > 2 && left.requires_grad() {
            return self.left_vector_matmul_gradient(left, right);
        }
        let matrix_product = left.shape().len() == 2 && right.shape().len() == 2;
        let left_column_major = matrix_product && is_column_major_matrix(left);
        let right_column_major = matrix_product && is_column_major_matrix(right);
        let (a, b) = (left.clone(), right.clone());
        let (left_shape, right_shape) = (left.shape().to_vec(), right.shape().to_vec());
        self.record_gradient([
            GradientEdge::new(left, move |g| {
                let g = matrix_seed(g, left_vector, right_vector)?;
                let b = if right_vector {
                    b.reshape(&[b.numel(), 1])?
                } else {
                    b.clone()
                };
                let result = if left_column_major {
                    b.conj().matmul(&g.transpose(-2, -1)?)?.transpose(-2, -1)?
                } else {
                    g.matmul(&b.adjoint()?)?
                };
                let shape = if left_vector {
                    vec![1, left_shape[0]]
                } else {
                    left_shape.clone()
                };
                result.sum_to_size(&shape)?.reshape(&left_shape)
            })
            .saving(right),
            GradientEdge::new(right, move |g| {
                let g = matrix_seed(g, left_vector, right_vector)?;
                let a = if left_vector {
                    a.reshape(&[1, a.numel()])?
                } else {
                    a.clone()
                };
                let result = if right_column_major {
                    g.transpose(-2, -1)?.matmul(&a.conj())?.transpose(-2, -1)?
                } else {
                    a.adjoint()?.matmul(&g)?
                };
                let shape = if right_vector {
                    vec![right_shape[0], 1]
                } else {
                    right_shape.clone()
                };
                result.sum_to_size(&shape)?.reshape(&right_shape)
            })
            .saving(left),
        ])
    }

    fn left_vector_matmul_gradient(self, left: &Self, right: &Self) -> Self {
        let right_operand = right.clone();
        let left_operand = left.clone();
        let inner = left.numel();
        let rows = self.numel();
        let mut folded_shape = self.shape().to_vec();
        folded_shape.push(inner);
        self.record_gradient([
            GradientEdge::new(left, move |g| {
                let matrix = right_operand.transpose(-2, -1)?.reshape(&[rows, inner])?;
                matrix.adjoint()?.matmul(&g.reshape(&[rows])?)
            })
            .saving(right),
            GradientEdge::new(right, move |g| {
                g.reshape(&[rows, 1])?
                    .matmul(&left_operand.conj().reshape(&[1, inner])?)?
                    .reshape(&folded_shape)?
                    .transpose(-2, -1)
            })
            .saving(left),
        ])
    }

    pub(super) fn sum_gradient(
        self,
        input: &Self,
        dims: Option<&[isize]>,
        keepdim: bool,
    ) -> Result<Self> {
        if !self.requires_grad() {
            return Ok(self);
        }
        let shape = signed_sizes(input.shape())?;
        let axes = match dims {
            Some(dims) if !dims.is_empty() => axis_mask(dims, shape.len())?,
            _ => vec![true; shape.len()],
        };
        let kept: Vec<_> = input
            .shape()
            .iter()
            .zip(axes)
            .map(|(&dim, reduced)| if reduced { 1 } else { dim })
            .collect();
        Ok(self.unary_gradient(input, move |g| {
            let g = if keepdim {
                g.clone()
            } else {
                g.reshape(&kept)?
            };
            g.expand(&shape)
        }))
    }

    pub(super) fn slice_gradient(
        self,
        input: &Self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        if !self.requires_grad() {
            return Ok(self);
        }
        let (axis, first, last) = input.layout().slice_range(dim, start, end, step)?;
        let shape = input.shape().to_vec();
        Ok(self.unary_gradient(input, move |g| {
            let positions: Vec<_> = (first..last)
                .step_by(step)
                .map(|index| index as i64)
                .collect();
            let count = positions.len();
            let index = if g.is_meta() {
                Self::empty(&[count], crate::DType::I64, g.device(), false)?
            } else {
                Self::new::<i64>(positions, &[count], false)?
            };
            let zeros = Self::zeros(&shape, g.dtype(), g.device(), false)?;
            let output = zeros.index_copy(axis as isize, &index, g)?;
            Ok(output.unary_gradient(g, move |back| back.slice(dim, start, end, step)))
        }))
    }

    pub(super) fn overwrite_gradient(self, original: &Self, values: &Self, indices: &Self) -> Self {
        let original_indices = indices.clone();
        let value_indices = indices.clone();
        let length = original.numel();
        self.record_gradient([
            GradientEdge::new(original, move |g| zero_at_indices(g, &original_indices)),
            GradientEdge::new(values, move |g| select_positions(g, &value_indices, length)),
        ])
    }

    pub(super) fn storage_view_gradient(self, base: &Self) -> Self {
        if !self.requires_grad() || self.is_meta() || !base.layout().is_non_overlapping_dense() {
            return self;
        }
        let base_layout = base.layout().clone();
        let view_layout = self.layout().clone();
        self.unary_gradient(base, move |gradient| {
            let positions: HashMap<_, _> = (0..base_layout.len)
                .map(|index| (base_layout.position(index), index))
                .collect();
            let indices: Option<Vec<_>> = (0..view_layout.len)
                .map(|index| {
                    positions
                        .get(&view_layout.position(index))
                        .and_then(|&index| i64::try_from(index).ok())
                })
                .collect();
            let indices = indices.ok_or(Error::InvalidArgument(
                "gradient view extends outside its differentiable base",
            ))?;
            let indices = Self::new(indices, &[view_layout.len], false)?;
            accumulate_positions(
                &gradient.reshape(&[view_layout.len])?,
                &indices,
                base_layout.len,
            )?
            .reshape(&base_layout.shape)
        })
    }
}

fn zero_at_indices(input: &TypedTensor, indices: &TypedTensor) -> Result<TypedTensor> {
    let result = input.index_fill(0, indices, ScalarValue::Integer(0))?;
    let indices = indices.clone();
    Ok(result.unary_gradient(input, move |g| zero_at_indices(g, &indices)))
}

fn select_positions(
    input: &TypedTensor,
    indices: &TypedTensor,
    length: usize,
) -> Result<TypedTensor> {
    let result = input.index_select(0, indices)?;
    let indices = indices.clone();
    Ok(result.unary_gradient(input, move |g| accumulate_positions(g, &indices, length)))
}

fn accumulate_positions(
    input: &TypedTensor,
    indices: &TypedTensor,
    length: usize,
) -> Result<TypedTensor> {
    let zeros = TypedTensor::zeros(&[length], input.dtype(), input.device(), false)?;
    let result = zeros.index_add(0, indices, input, ScalarValue::Integer(1))?;
    let indices = indices.clone();
    Ok(result.unary_gradient(input, move |g| select_positions(g, &indices, length)))
}

fn graph_id(tensor: &TypedTensor) -> *const () {
    with_tensor!(tensor, |input| input.id(), meta | input | input.graph_id())
}

fn is_column_major_matrix(tensor: &TypedTensor) -> bool {
    tensor.strides() == [1, tensor.shape()[0]]
}

fn matrix_seed(
    gradient: &TypedTensor,
    left_vector: bool,
    right_vector: bool,
) -> Result<TypedTensor> {
    let mut shape = gradient.shape().to_vec();
    if right_vector {
        shape.push(1);
    }
    if left_vector {
        shape.insert(shape.len() - 1, 1);
    }
    gradient.reshape(&shape)
}
