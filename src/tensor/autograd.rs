use std::any::Any;
use std::cell::RefCell;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::rc::{Rc, Weak};

use crate::{Error, Result, TensorElement};

use super::{accumulate, CpuTensor, Node, SavedVersion};

pub(super) type Gradient = Box<dyn Any>;
pub(super) type Gradients = HashMap<*const (), Gradient>;
pub(super) type Pending<'a> = Vec<(&'a dyn BackwardNode, bool)>;
type PullbackFn<T> = Box<dyn Fn(&[T]) -> Gradient>;

enum Pullback<T> {
    Apply(PullbackFn<T>),
    NoGradient,
    Unsupported(&'static str),
    Released,
}

pub(super) struct Edge<T: TensorElement> {
    input: Rc<dyn BackwardNode>,
    pullback: RefCell<Pullback<T>>,
    saved_versions: RefCell<Vec<SavedVersion>>,
    _leaf_shape: Option<Rc<[usize]>>,
}

/// A leaf's current layout can change while live edges retain its previous gradient shape.
#[derive(Default)]
pub(super) struct LeafShape {
    current: RefCell<Option<Vec<usize>>>,
    accumulator: RefCell<Option<Weak<[usize]>>>,
}

impl LeafShape {
    pub(super) fn capture(&self, shape: &[usize]) -> Rc<[usize]> {
        let mut accumulator = self.accumulator.borrow_mut();
        if let Some(shape) = accumulator.as_ref().and_then(Weak::upgrade) {
            return shape;
        }
        let shape = Rc::from(shape);
        *accumulator = Some(Rc::downgrade(&shape));
        shape
    }

    pub(super) fn update(&self, shape: &[usize]) {
        self.current.replace(Some(shape.to_vec()));
    }

    pub(super) fn check(&self, shape: &[usize], stored_shape: Option<&[usize]>) -> Result<()> {
        if self
            .current
            .borrow()
            .as_deref()
            .is_some_and(|current| current != shape)
            || stored_shape.is_some_and(|stored| stored != shape)
        {
            return Err(Error::InvalidArgument(
                "gradient size must match the leaf tensor shape",
            ));
        }
        if self
            .accumulator
            .borrow()
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|expected| expected.as_ref() != shape)
        {
            return Err(Error::InvalidArgument(INVALID_GRADIENT_SHAPE));
        }
        Ok(())
    }
}

impl<T: TensorElement> Edge<T> {
    pub(super) fn new(input: &CpuTensor<T>, pullback: impl Fn(&[T]) -> Vec<T> + 'static) -> Self {
        Self::cast(input, pullback)
    }

    pub(super) fn cast<U: TensorElement>(
        input: &CpuTensor<U>,
        pullback: impl Fn(&[T]) -> Vec<U> + 'static,
    ) -> Self {
        Self {
            input: input.0.clone(),
            pullback: RefCell::new(Pullback::Apply(Box::new(move |gradient| {
                Box::new(pullback(gradient))
            }))),
            saved_versions: RefCell::new(Vec::new()),
            _leaf_shape: (crate::is_grad_enabled() && input.requires_grad() && input.is_leaf())
                .then(|| input.0.leaf_shape.capture(input.shape())),
        }
    }

    pub(super) fn unsupported<U: TensorElement>(
        input: &CpuTensor<U>,
        message: &'static str,
    ) -> Self {
        Self {
            input: input.0.clone(),
            pullback: RefCell::new(Pullback::Unsupported(message)),
            saved_versions: RefCell::new(Vec::new()),
            _leaf_shape: None,
        }
    }

    pub(super) fn no_gradient<U: TensorElement>(input: &CpuTensor<U>) -> Self {
        Self {
            input: input.0.clone(),
            pullback: RefCell::new(Pullback::NoGradient),
            saved_versions: RefCell::new(Vec::new()),
            _leaf_shape: None,
        }
    }

    pub(super) fn saving(mut self, tensors: &[&CpuTensor<T>]) -> Self {
        self.saved_versions.get_mut().extend(
            tensors
                .iter()
                .map(|tensor| SavedVersion::new(&tensor.0.storage)),
        );
        self
    }

    pub(super) fn save_version(&mut self, version: SavedVersion) {
        self.saved_versions.get_mut().push(version);
    }

    pub(super) fn saving_versions(mut self, versions: &[&SavedVersion]) -> Self {
        self.saved_versions
            .get_mut()
            .extend(versions.iter().map(|&version| version.clone()));
        self
    }

    pub(super) fn is_tracked(&self) -> bool {
        tracks_gradients(self.input.as_ref())
    }
}

pub(super) trait BackwardNode: Any {
    fn id(&self) -> *const ();
    fn grad_flag(&self) -> bool;
    fn view_source(&self) -> Option<&dyn BackwardNode>;
    fn queue_parents<'a>(&'a self, pending: &mut Pending<'a>) -> Result<()>;
    fn propagate(&self, gradients: &mut Gradients);
    fn accumulate_gradient(&self, total: &mut dyn Any, contribution: Gradient);
    fn release_saved(&self);
}

pub(super) const FREED_GRAPH: &str = "saved tensors were freed by a previous backward pass";
pub(super) const INVALID_GRADIENT_SHAPE: &str =
    "backward returned an invalid gradient shape for the existing history";

pub(super) fn tracks_gradients(mut tensor: &dyn BackwardNode) -> bool {
    loop {
        if tensor.grad_flag() {
            return true;
        }
        let Some(source) = tensor.view_source() else {
            return false;
        };
        tensor = source;
    }
}

impl<T: TensorElement> Node<T> {
    pub(super) fn saved_were_released(&self) -> bool {
        self.edges
            .iter()
            .any(|edge| matches!(*edge.pullback.borrow(), Pullback::Released))
    }
}

impl<T: TensorElement> BackwardNode for Node<T> {
    fn id(&self) -> *const () {
        std::ptr::from_ref(self).cast()
    }

    fn grad_flag(&self) -> bool {
        self.requires_grad.get()
    }

    fn view_source(&self) -> Option<&dyn BackwardNode> {
        self.view.as_ref().map(|view| view.source.as_ref())
    }

    fn queue_parents<'a>(&'a self, pending: &mut Pending<'a>) -> Result<()> {
        if self.edges.is_empty() && self.requires_grad.get() {
            let gradient = self.grad.borrow();
            self.leaf_shape.check(
                &self.layout.shape,
                gradient.as_ref().map(|grad| grad.layout.shape.as_slice()),
            )?;
        }
        if let Some(saved) = self
            .view
            .as_ref()
            .and_then(|view| view.no_grad_version.as_ref())
        {
            saved.check()?;
        }
        for edge in &self.edges {
            for saved in &*edge.saved_versions.borrow() {
                saved.check()?;
            }
            match *edge.pullback.borrow() {
                Pullback::Unsupported(message) => return Err(Error::InvalidArgument(message)),
                Pullback::Released => return Err(Error::InvalidArgument(FREED_GRAPH)),
                Pullback::NoGradient => {}
                Pullback::Apply(_) => pending.push((edge.input.as_ref(), false)),
            }
        }
        Ok(())
    }

    fn propagate(&self, gradients: &mut Gradients) {
        let gradient = gradients
            .remove(&self.id())
            .expect("each reachable tensor receives a gradient");
        let gradient = gradient
            .downcast_ref::<Vec<T>>()
            .expect("gradient matches the node dtype");
        if self.edges.is_empty() && self.requires_grad.get() {
            let mut stored = self.grad.borrow_mut();
            let stored = stored.get_or_insert_with(|| super::LeafGradient {
                layout: if self.transposed_leaf {
                    self.layout.preserved_dense()
                } else {
                    super::layout::Layout::dense(self.layout.shape.clone(), self.layout.len)
                },
                values: vec![T::ZERO; gradient.len()],
            });
            accumulate(&mut stored.values, gradient);
        }
        for edge in &self.edges {
            let pullback = edge.pullback.borrow();
            let pullback = match &*pullback {
                Pullback::Apply(pullback) => pullback,
                Pullback::NoGradient => continue,
                Pullback::Unsupported(_) | Pullback::Released => {
                    unreachable!("backward preflight checked supported pullbacks")
                }
            };
            let contribution = pullback(gradient);
            match gradients.entry(edge.input.id()) {
                Entry::Vacant(entry) => {
                    entry.insert(contribution);
                }
                Entry::Occupied(mut entry) => {
                    edge.input
                        .accumulate_gradient(entry.get_mut().as_mut(), contribution);
                }
            }
        }
    }

    fn accumulate_gradient(&self, total: &mut dyn Any, contribution: Gradient) {
        let total = total
            .downcast_mut::<Vec<T>>()
            .expect("gradient matches the node dtype");
        let contribution = contribution
            .downcast_ref::<Vec<T>>()
            .expect("pullback matches the destination dtype");
        accumulate(total, contribution);
    }

    fn release_saved(&self) {
        let mut released = false;
        for edge in &self.edges {
            let mut saved = edge.saved_versions.borrow_mut();
            if !saved.is_empty() {
                saved.clear();
                edge.pullback.replace(Pullback::Released);
                released = true;
            }
        }
        if released {
            self.derivative.replace(None);
        }
    }
}

pub(super) fn backward<T: TensorElement>(node: &Node<T>, gradient: &[T]) -> Result<()> {
    run_backward(node, Box::new(gradient.to_vec()))
}

pub(super) fn run_backward(node: &dyn BackwardNode, seed: Gradient) -> Result<()> {
    run_backward_with_retention(node, seed, true)
}

pub(super) fn run_backward_with_retention(
    node: &dyn BackwardNode,
    seed: Gradient,
    retain_graph: bool,
) -> Result<()> {
    if !node.grad_flag() {
        return Err(Error::InvalidArgument("backward requires a tracked tensor"));
    }
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    let mut pending: Pending<'_> = vec![(node, false)];
    while let Some((tensor, ready)) = pending.pop() {
        if ready {
            order.push(tensor);
        } else if visited.insert(tensor.id()) {
            pending.push((tensor, true));
            tensor.queue_parents(&mut pending)?;
        }
    }
    let mut gradients = HashMap::from([(node.id(), seed)]);
    for tensor in order.into_iter().rev() {
        tensor.propagate(&mut gradients);
        if !retain_graph {
            tensor.release_saved();
        }
    }
    Ok(())
}
