use std::any::Any;
use std::cell::{Cell, RefCell};
use std::fmt;
use std::rc::Rc;

use crate::{check_length, is_grad_enabled, numel, DType, Error, Result};

use super::{
    autograd::{run_backward, tracks_gradients, BackwardNode, Gradient, Gradients, Pending},
    axis::{axis_mask, normalize_axis, permutation, transpose_axes},
    broadcast_shape, check_requires_grad,
    layout::{infer_shape, strided_span, view_strides, Layout},
    matmul::matmul_shape,
    storage::{SavedVersion, Versioned},
    Binary, TypedTensor,
};

/// Metadata for a strided tensor on the Meta device. Its storage holds only a version counter.
#[derive(Clone)]
pub struct MetaTensor(Rc<MetaNode>);

struct MetaNode {
    layout: Layout,
    dtype: DType,
    storage: Rc<Cell<u64>>,
    requires_grad: Cell<bool>,
    grad: Rc<RefCell<Option<MetaTensor>>>,
    leaf_shape: Rc<super::autograd::LeafShape>,
    parents: Vec<MetaTensor>,
    parent_leaf_shapes: Vec<Rc<[usize]>>,
    saved: Vec<SavedVersion>,
    released: Cell<bool>,
    derivative: RefCell<Option<super::typed::GradientHistory>>,
    view_source: Option<MetaTensor>,
    needs_cpu_data: bool,
    backward_error: Option<&'static str>,
    stops_gradient: bool,
    dense_input_gradient: bool,
}

impl Versioned for Cell<u64> {
    fn version(&self) -> u64 {
        self.get()
    }
}

impl fmt::Debug for MetaTensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MetaTensor")
            .field("shape", &self.shape())
            .field("strides", &self.strides())
            .field("dtype", &self.dtype())
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}

impl MetaTensor {
    pub(super) fn leaf(layout: Layout, dtype: DType, requires_grad: bool) -> Self {
        Self::leaf_node(layout, dtype, requires_grad, Rc::new(Cell::new(0)))
    }

    fn leaf_node(
        layout: Layout,
        dtype: DType,
        requires_grad: bool,
        storage: Rc<Cell<u64>>,
    ) -> Self {
        Self(Rc::new(MetaNode {
            layout,
            dtype,
            storage,
            requires_grad: Cell::new(requires_grad),
            grad: Rc::default(),
            leaf_shape: Rc::default(),
            parents: Vec::new(),
            parent_leaf_shapes: Vec::new(),
            saved: Vec::new(),
            released: Cell::new(false),
            derivative: RefCell::new(None),
            view_source: None,
            needs_cpu_data: false,
            backward_error: None,
            stops_gradient: false,
            dense_input_gradient: false,
        }))
    }

    pub(super) fn from_cpu(layout: &Layout, dtype: DType, requires_grad: bool) -> Self {
        let mut output = Self::leaf(layout.preserved_dense(), dtype, false);
        if is_grad_enabled() && requires_grad && dtype.is_differentiable() {
            let node = Rc::get_mut(&mut output.0).expect("new metadata node is unique");
            node.requires_grad.set(true);
            node.needs_cpu_data = true;
        }
        output
    }

    pub(super) fn operation<'a>(
        layout: Layout,
        dtype: DType,
        parents: impl IntoIterator<Item = &'a TypedTensor>,
        saved: Vec<SavedVersion>,
    ) -> Self {
        let mut output = Self::leaf(layout, dtype, false);
        if is_grad_enabled() && dtype.is_differentiable() {
            let node = Rc::get_mut(&mut output.0).expect("new metadata node is unique");
            for parent in parents.into_iter().filter(|parent| parent.requires_grad()) {
                match parent {
                    TypedTensor::Meta(input) => node.add_parent(input),
                    _ => node.needs_cpu_data = true,
                }
            }
            let tracked = node.needs_cpu_data || !node.parents.is_empty();
            node.requires_grad.set(tracked);
            if tracked {
                node.saved = saved;
            }
        }
        output
    }

    fn unary(&self, layout: Layout, dtype: DType) -> Self {
        let mut output = Self::leaf(layout, dtype, false);
        if is_grad_enabled() && self.requires_grad() && dtype.is_differentiable() {
            let node = Rc::get_mut(&mut output.0).expect("new metadata node is unique");
            node.add_parent(self);
            node.requires_grad.set(true);
        }
        output
    }

    fn alias(&self, layout: Layout, dtype: DType) -> Self {
        let recording = is_grad_enabled() && self.requires_grad();
        let mut output = Self::leaf_node(layout, dtype, recording, self.0.storage.clone());
        let node = Rc::get_mut(&mut output.0).expect("new metadata node is unique");
        node.view_source = Some(self.clone());
        if recording {
            node.add_parent(self);
        } else if !is_grad_enabled() {
            node.saved.push(self.saved_version());
        }
        output
    }

    fn view_layout(&self, mut layout: Layout) -> Self {
        layout.conjugated = self.is_conj();
        layout.negated = self.layout().negated;
        self.alias(layout, self.dtype())
    }

    pub(super) fn dtype(&self) -> DType {
        self.0.dtype
    }

    pub(super) fn layout(&self) -> &Layout {
        &self.0.layout
    }

    pub(super) fn shape(&self) -> &[usize] {
        &self.layout().shape
    }

    pub(super) fn strides(&self) -> &[usize] {
        &self.layout().strides
    }

    pub(super) fn storage_offset(&self) -> usize {
        self.layout().offset
    }

    pub(super) fn numel(&self) -> usize {
        self.layout().len
    }

    pub(super) fn is_contiguous(&self) -> bool {
        self.layout().contiguous
    }

    pub(super) fn requires_grad(&self) -> bool {
        tracks_gradients(self.0.as_ref())
    }

    pub(super) fn requires_grad_(&self, enabled: bool) -> Result<()> {
        check_requires_grad(self.dtype(), enabled)?;
        if !self.is_leaf() && !enabled {
            return Err(Error::InvalidArgument(
                "only leaf tensors can disable requires_grad",
            ));
        }
        self.0.requires_grad.set(enabled);
        Ok(())
    }

    pub(super) fn is_leaf(&self) -> bool {
        self.0.parents.is_empty() && !self.0.needs_cpu_data
    }

    pub(super) fn grad(&self) -> Option<Self> {
        self.0.grad.borrow().clone()
    }

    pub(super) fn zero_grad(&self) {
        self.0.grad.replace(None);
    }

    pub(super) fn version(&self) -> u64 {
        self.0.storage.get()
    }

    pub(super) fn is_view(&self) -> bool {
        self.0.view_source.is_some()
    }

    pub(super) fn view_base_id(&self) -> Option<*const ()> {
        let mut base = self.0.view_source.as_ref()?;
        while let Some(source) = &base.0.view_source {
            base = source;
        }
        Some(base.graph_id())
    }

    pub(super) fn mutation_base(&self) -> Result<Self> {
        let mut base = self;
        while let Some(source) = &base.0.view_source {
            if !base.0.saved.is_empty() && base.0.parents.is_empty() {
                return Err(Error::InvalidArgument(
                    "in-place write to a view created under no_grad",
                ));
            }
            base = source;
        }
        Ok(base.clone())
    }

    pub(super) fn transpose_without_grad(&self, layout: Layout) -> Self {
        let mut output = Self::leaf_node(layout, self.dtype(), true, self.0.storage.clone());
        let node = Rc::get_mut(&mut output.0).expect("new metadata node is unique");
        if self.is_leaf() {
            node.grad = self.0.grad.clone();
            node.leaf_shape = self.0.leaf_shape.clone();
            node.leaf_shape.update(&node.layout.shape);
        } else {
            node.add_parent(self);
            if node.layout.shape != self.shape() {
                node.backward_error = Some(super::autograd::INVALID_GRADIENT_SHAPE);
            }
        }
        output
    }

    pub(super) fn shares_storage(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0.storage, &other.0.storage)
    }

    pub(super) fn graph_id(&self) -> *const () {
        self.0.id()
    }

    pub(super) fn gradient_history(&self) -> Result<super::typed::GradientHistory> {
        if self.0.released.get() {
            return Err(Error::InvalidArgument(super::autograd::FREED_GRAPH));
        }
        self.0
            .derivative
            .borrow()
            .clone()
            .ok_or(Error::InvalidArgument(
                "higher-order gradients are unsupported for an operation in this graph",
            ))
    }

    pub(super) fn record_gradient(&self, history: super::typed::GradientHistory) {
        self.0.derivative.replace(Some(history));
    }

    pub(super) fn resized_output(&self, layout: Layout) -> Self {
        Self::leaf_node(layout, self.dtype(), false, self.0.storage.clone())
    }

    pub(super) fn saved_version(&self) -> SavedVersion {
        SavedVersion::new(&self.0.storage)
    }

    pub(super) fn detach(&self) -> Self {
        Self::leaf_node(
            self.layout().clone(),
            self.dtype(),
            false,
            self.0.storage.clone(),
        )
    }

    pub(super) fn fill_(&self) -> Result<()> {
        self.check_grad_for_write(false)?;
        self.bump_version()
    }

    pub(super) fn bump_version(&self) -> Result<()> {
        let version = self
            .version()
            .checked_add(1)
            .ok_or(Error::InvalidArgument("tensor version counter overflow"))?;
        self.0.storage.set(version);
        Ok(())
    }

    pub(super) fn check_grad_for_write(&self, source_requires_grad: bool) -> Result<()> {
        if is_grad_enabled() && (self.requires_grad() || source_requires_grad) {
            return Err(Error::InvalidArgument(
                "in-place operation on a tracked tensor requires no_grad",
            ));
        }
        Ok(())
    }

    pub(super) fn to_dtype(&self, dtype: DType) -> Self {
        self.unary(self.layout().preserved_dense(), dtype)
    }

    pub(super) fn as_strided(
        &self,
        shape: &[usize],
        strides: &[usize],
        storage_offset: Option<usize>,
    ) -> Result<Self> {
        check_length(shape.len(), strides.len())?;
        let len = numel(shape)?;
        let offset = storage_offset.unwrap_or_else(|| self.storage_offset());
        strided_span(shape, strides, offset, len)?;
        Ok(self.view_layout(Layout::strided(
            shape.to_vec(),
            strides.to_vec(),
            offset,
            len,
        )))
    }

    pub(super) fn expand(&self, sizes: &[isize]) -> Result<Self> {
        Ok(self.view_layout(self.layout().expanded(sizes)?))
    }

    pub(super) fn view(&self, sizes: &[isize]) -> Result<Self> {
        self.reshape_layout(infer_shape(sizes, self.numel())?, true)
    }

    pub(super) fn reshape(&self, shape: &[usize]) -> Result<Self> {
        self.reshape_layout(shape.to_vec(), false)
    }

    pub(super) fn reshape_inferred(&self, sizes: &[isize]) -> Result<Self> {
        self.reshape_layout(infer_shape(sizes, self.numel())?, false)
    }

    fn reshape_layout(&self, shape: Vec<usize>, view_only: bool) -> Result<Self> {
        let len = self.numel();
        check_length(numel(&shape)?, len)?;
        match view_strides(self.layout(), &shape) {
            Some(strides) => {
                Ok(self.view_layout(Layout::strided(shape, strides, self.storage_offset(), len)))
            }
            None if view_only => Err(Error::InvalidArgument(
                "view shape is incompatible with the input strides",
            )),
            None => Ok(self.unary(Layout::dense(shape, len), self.dtype())),
        }
    }

    pub(super) fn transpose(&self, first: isize, second: isize) -> Result<Self> {
        let axes = transpose_axes(first, second, self.shape().len())?;
        self.permute(&axes)
    }

    pub(super) fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        let (axis, start, end) = self.layout().slice_range(dim, start, end, step)?;
        self.slice_axis(axis, start, end, step)
    }

    pub(super) fn narrow(&self, dim: isize, start: isize, length: usize) -> Result<Self> {
        let (axis, start, end) = self.layout().narrow_range(dim, start, length)?;
        self.slice_axis(axis, start, end, 1)
    }

    pub(super) fn slice_axis(
        &self,
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<Self> {
        Ok(self.view_layout(self.layout().slice_axis(axis, start, end, step)?))
    }

    pub(super) fn select(&self, dim: isize, index: isize) -> Result<Self> {
        let (axis, index) = self.layout().select_index(dim, index)?;
        self.select_axis(axis, index)
    }

    pub(super) fn select_axis(&self, axis: usize, index: usize) -> Result<Self> {
        Ok(self.view_layout(self.layout().select_axis(axis, index)?))
    }

    pub(super) fn unsqueeze(&self, dim: isize) -> Result<Self> {
        Ok(self.view_layout(self.layout().unsqueezed(dim)?))
    }

    pub(super) fn squeeze(&self) -> Self {
        self.view_layout(self.layout().squeezed(|_| true))
    }

    pub(super) fn squeeze_dim(&self, dim: isize) -> Result<Self> {
        let axis = normalize_axis(dim, self.shape().len().max(1))?;
        Ok(self.view_layout(self.layout().squeezed(|i| i == axis)))
    }

    pub(super) fn squeeze_dims(&self, dims: &[isize]) -> Result<Self> {
        let selected = axis_mask(dims, self.shape().len())?;
        Ok(self.view_layout(self.layout().squeezed(|i| selected[i])))
    }

    pub(super) fn alias_tensor(&self) -> Self {
        self.view_layout(self.layout().clone())
    }

    pub(super) fn flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self> {
        match self.layout().flattened_shape(start_dim, end_dim)? {
            Some(shape) => self.reshape_layout(shape, false),
            None => Ok(self.clone()),
        }
    }

    pub(super) fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> Result<Self> {
        Ok(self.view_layout(self.layout().diagonal(offset, dim1, dim2)?.layout))
    }

    pub(super) fn unfold(&self, dim: isize, size: usize, step: usize) -> Result<Self> {
        let (layout, _) = self.layout().unfolded(dim, size, step)?;
        Ok(self.view_layout(layout))
    }

    pub(super) fn permute(&self, dims: &[isize]) -> Result<Self> {
        let axes = permutation(dims, self.shape().len())?;
        let shape = axes.iter().map(|&axis| self.shape()[axis]).collect();
        let strides = axes.iter().map(|&axis| self.strides()[axis]).collect();
        Ok(self.view_layout(Layout::strided(
            shape,
            strides,
            self.storage_offset(),
            self.numel(),
        )))
    }

    pub(super) fn contiguous(&self) -> Self {
        if self.is_contiguous() {
            return self.clone();
        }
        self.unary(
            Layout::dense(self.shape().to_vec(), self.numel()),
            self.dtype(),
        )
    }

    pub(super) fn clone_tensor(&self) -> Self {
        self.unary(self.layout().preserved_dense(), self.dtype())
    }

    pub(super) fn is_conj(&self) -> bool {
        self.layout().conjugated
    }

    pub(super) fn conj(&self) -> Self {
        if !self.dtype().is_complex() {
            return self.clone();
        }
        let mut layout = self.layout().clone();
        layout.conjugated = !layout.conjugated;
        self.alias(layout, self.dtype())
    }

    pub(super) fn resolve_conj(&self) -> Self {
        if self.is_conj() {
            self.clone_tensor()
        } else {
            self.clone()
        }
    }

    pub(super) fn conj_physical(&self) -> Self {
        if self.dtype().is_complex() {
            self.clone_tensor()
        } else {
            self.clone()
        }
    }

    pub(super) fn real(&self) -> Result<Self> {
        if self.dtype().is_complex() {
            self.component_view(false)
        } else {
            Ok(self.clone())
        }
    }

    pub(super) fn imag(&self) -> Result<Self> {
        self.component_view(true)
    }

    fn component_view(&self, imaginary: bool) -> Result<Self> {
        let dtype = real_dtype(self.dtype())
            .ok_or(Error::InvalidArgument("imag requires a complex dtype"))?;
        Ok(self.alias(self.layout().component_layout(imaginary)?, dtype))
    }

    pub(super) fn view_as_real(&self) -> Result<Self> {
        let dtype = real_dtype(self.dtype()).ok_or(Error::InvalidArgument(
            "view_as_real requires a complex dtype",
        ))?;
        Ok(self.alias(self.layout().real_pair_layout()?, dtype))
    }

    pub(super) fn view_as_complex(&self) -> Result<Self> {
        let dtype = complex_dtype(self.dtype()).ok_or(Error::InvalidArgument(
            "view_as_complex requires F16, F32, or F64",
        ))?;
        Ok(self.alias(self.layout().complex_pair_layout()?, dtype))
    }

    pub(super) fn complex(left: &TypedTensor, right: &TypedTensor) -> Result<Self> {
        let dtype = complex_dtype(left.dtype())
            .filter(|_| left.dtype() == right.dtype())
            .ok_or(Error::InvalidArgument(
                "complex requires both components to have the same dtype (F16, F32, or F64)",
            ))?;
        let shape = broadcast_shape(left.shape(), right.shape())?;
        let len = numel(&shape)?;
        let layout = Layout::ordered_dense(shape, len, &[left.layout(), right.layout()]);
        Ok(Self::operation(layout, dtype, [left, right], Vec::new()))
    }

    pub(super) fn cat(inputs: &[TypedTensor], layout: Layout, dtype: DType) -> Self {
        Self::operation(layout, dtype, inputs, Vec::new())
    }

    pub(super) fn binary(
        left: &TypedTensor,
        right: &TypedTensor,
        dtype: DType,
        operation: Binary,
    ) -> Result<Self> {
        let shape = broadcast_shape(left.shape(), right.shape())?;
        let len = numel(&shape)?;
        let layout = Layout::ordered_dense(shape, len, &[left.layout(), right.layout()]);
        let mut saved = Vec::new();
        if is_grad_enabled() {
            if matches!(operation, Binary::Mul | Binary::Div) && right.requires_grad() {
                saved.push(left.saved_version());
            }
            if (operation == Binary::Mul && left.requires_grad())
                || (operation == Binary::Div && (left.requires_grad() || right.requires_grad()))
            {
                saved.push(right.saved_version());
            }
        }
        Ok(Self::operation(layout, dtype, [left, right], saved))
    }

    pub(super) fn matmul(left: &TypedTensor, right: &TypedTensor) -> Result<Self> {
        let dtype = matmul_dtype(left, right)?;
        Self::matrix_product(left, right, dtype)
    }

    pub(super) fn matrix_product(
        left: &TypedTensor,
        right: &TypedTensor,
        dtype: DType,
    ) -> Result<Self> {
        let shape = matmul_shape(left.shape(), right.shape())?.shape;
        let len = numel(&shape)?;
        let layout = Layout::dense(shape, len);
        let mut saved = Vec::new();
        if is_grad_enabled() {
            if right.requires_grad() {
                saved.push(left.saved_version());
            }
            if left.requires_grad() {
                saved.push(right.saved_version());
            }
        }
        Ok(Self::operation(layout, dtype, [left, right], saved))
    }

    pub(super) fn reduction(
        &self,
        layout: Layout,
        dtype: DType,
        mut saved: Vec<SavedVersion>,
        save_output: bool,
    ) -> Self {
        let mut result = self.unary(layout, dtype);
        if result.requires_grad() {
            if save_output {
                saved.push(result.saved_version());
            }
            Rc::get_mut(&mut result.0)
                .expect("new metadata node is unique")
                .saved = saved;
        }
        result
    }

    pub(super) fn indexed_reduction(&self, layout: Layout, saved: Vec<SavedVersion>) -> Self {
        let mut result = self.reduction(layout, self.dtype(), saved, false);
        if result.requires_grad() {
            Rc::get_mut(&mut result.0)
                .expect("new metadata node is unique")
                .dense_input_gradient = true;
        }
        result
    }

    pub(super) fn backward(&self) -> Result<()> {
        if self.dtype().is_complex() {
            return Err(Error::InvalidArgument(
                "complex outputs require an explicit gradient",
            ));
        }
        check_length(self.numel(), 1)?;
        self.backward_seeded()
    }

    pub(super) fn unsupported_backward(&self, layout: Layout, message: &'static str) -> Self {
        self.unary(layout, self.dtype())
            .with_backward_error(message)
    }

    pub(super) fn with_backward_error(mut self, message: &'static str) -> Self {
        if self.requires_grad() {
            Rc::get_mut(&mut self.0)
                .expect("new metadata node is unique")
                .backward_error = Some(message);
        }
        self
    }

    pub(super) fn saving_output(mut self) -> Self {
        if self.requires_grad() {
            let version = self.saved_version();
            Rc::get_mut(&mut self.0)
                .expect("new metadata node is unique")
                .saved
                .push(version);
        }
        self
    }

    pub(super) fn without_input_gradient(mut self) -> Self {
        Rc::get_mut(&mut self.0)
            .expect("new metadata node is unique")
            .stops_gradient = true;
        self
    }

    pub(super) fn backward_seeded(&self) -> Result<()> {
        run_backward(self.0.as_ref(), Box::new(false))
    }

    pub(super) fn backward_with_retention(&self, retain_graph: bool) -> Result<()> {
        super::autograd::run_backward_with_retention(self.0.as_ref(), Box::new(false), retain_graph)
    }
}

impl MetaNode {
    fn add_parent(&mut self, parent: &MetaTensor) {
        if parent.is_leaf() && parent.requires_grad() {
            self.parent_leaf_shapes
                .push(parent.0.leaf_shape.capture(parent.shape()));
        }
        self.parents.push(parent.clone());
    }
}

impl BackwardNode for MetaNode {
    fn id(&self) -> *const () {
        std::ptr::from_ref(self).cast()
    }

    fn grad_flag(&self) -> bool {
        self.requires_grad.get()
    }

    fn view_source(&self) -> Option<&dyn BackwardNode> {
        self.view_source
            .as_ref()
            .map(|source| source.0.as_ref() as &dyn BackwardNode)
    }

    fn queue_parents<'a>(&'a self, pending: &mut Pending<'a>) -> Result<()> {
        if self.parents.is_empty() && self.grad_flag() {
            let gradient = self.grad.borrow();
            self.leaf_shape
                .check(&self.layout.shape, gradient.as_ref().map(MetaTensor::shape))?;
        }
        if self.needs_cpu_data {
            return Err(Error::NoData);
        }
        if let Some(message) = self.backward_error {
            return Err(Error::InvalidArgument(message));
        }
        if self.released.get() {
            return Err(Error::InvalidArgument(super::autograd::FREED_GRAPH));
        }
        for saved in &self.saved {
            saved.check()?;
        }
        if !self.stops_gradient {
            pending.extend(
                self.parents
                    .iter()
                    .map(|parent| (parent.0.as_ref() as &dyn BackwardNode, false)),
            );
        }
        Ok(())
    }

    fn propagate(&self, gradients: &mut Gradients) {
        let dense_gradient = *gradients
            .remove(&self.id())
            .expect("each reachable tensor receives a gradient")
            .downcast::<bool>()
            .expect("Meta gradients carry a layout hint");
        if self.parents.is_empty() && self.grad_flag() && self.grad.borrow().is_none() {
            let layout = if self.layout.is_non_overlapping_dense() {
                let dense = Layout::dense(self.layout.shape.clone(), self.layout.len);
                let obeys_contract = self
                    .layout
                    .shape
                    .iter()
                    .zip(&self.layout.strides)
                    .zip(&dense.strides)
                    .all(|((&size, &leaf), &incoming)| size == 1 || leaf == incoming);
                if dense_gradient && obeys_contract {
                    dense
                } else {
                    self.layout.preserved_dense()
                }
            } else {
                Layout::dense(self.layout.shape.clone(), self.layout.len)
            };
            self.grad
                .replace(Some(MetaTensor::leaf(layout, self.dtype, false)));
        }
        if !self.stops_gradient {
            for parent in &self.parents {
                gradients
                    .entry(parent.0.id())
                    .or_insert_with(|| Box::new(self.dense_input_gradient));
            }
        }
    }

    fn accumulate_gradient(&self, _total: &mut dyn Any, _contribution: Gradient) {
        // Meta gradients describe shape and dtype, so accumulation changes no metadata.
    }

    fn release_saved(&self) {
        if !self.saved.is_empty() {
            self.released.set(true);
            self.derivative.replace(None);
        }
    }
}

fn real_dtype(dtype: DType) -> Option<DType> {
    match dtype {
        DType::C32 => Some(DType::F16),
        DType::C64 => Some(DType::F32),
        DType::C128 => Some(DType::F64),
        _ => None,
    }
}

fn complex_dtype(dtype: DType) -> Option<DType> {
    match dtype {
        DType::F16 => Some(DType::C32),
        DType::F32 => Some(DType::C64),
        DType::F64 => Some(DType::C128),
        _ => None,
    }
}

/// The Meta decomposition uses mm for matrices, mv for matrix-vector
/// products, and bmm for products with broadcasted batch axes.
fn matmul_dtype(left: &TypedTensor, right: &TypedTensor) -> Result<DType> {
    let mut left_shape = left.shape();
    let mut right_shape = right.shape();
    let mut left_strides = left.strides();
    let mut right_strides = right.strides();
    if let ([left_batch, _, _], [right_batch, _, _]) = (left_shape, right_shape) {
        if left_batch != right_batch {
            if *left_batch == 1 && left.requires_grad() {
                left_shape = &left_shape[1..];
                left_strides = &left_strides[1..];
            } else if *right_batch == 1 && right.requires_grad() {
                right_shape = &right_shape[1..];
                right_strides = &right_strides[1..];
            }
        }
    }

    let mv_dtype = || left.dtype().promote(right.dtype());
    match (left_shape.len(), right_shape.len()) {
        (1, 1) if left.dtype() != right.dtype() => {
            return Err(Error::InvalidArgument(
                "dot product requires matching dtypes",
            ));
        }
        (2, 1) => return Ok(mv_dtype()),
        (1..=2, 1..=2) => return Ok(left.dtype()),
        _ => {}
    }
    let transpose = right_shape.len() > left_shape.len();
    let (large, shape, strides, small, small_rank) = if transpose {
        (right, right_shape, right_strides, left, left_shape.len())
    } else {
        (left, left_shape, left_strides, right, right_shape.len())
    };
    if small_rank <= 2 {
        let rank = shape.len();
        let fold = small.requires_grad()
            || (left_shape.len() != 2
                && (large.numel() == 0
                    || (0..rank - 2).all(|i| {
                        let next = if transpose && i + 1 == rank - 2 {
                            rank - 1
                        } else {
                            i + 1
                        };
                        strides[next].checked_mul(shape[next]) == Some(strides[i])
                    })));
        if fold {
            return Ok(if small_rank == 1 {
                mv_dtype()
            } else {
                large.dtype()
            });
        }
    }
    Ok(right.dtype())
}
