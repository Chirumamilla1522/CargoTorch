use std::{any::Any, collections::HashMap, rc::Rc};

use crate::{is_grad_enabled, no_grad, Error, Result, ScalarValue};

use super::{selection::signed_sizes, CpuTensor, TypedTensor};

impl TypedTensor {
    /// Records a CPU add in the graph and updates the supplied handles sharing the
    /// destination allocation. Previous forward operations retain their original history.
    pub fn record_add_<'a>(
        &self,
        other: &Self,
        alpha: ScalarValue,
        handles: impl Iterator<Item = &'a mut Self>,
    ) -> Result<()> {
        if !self.record_write(other) {
            return self.add_scaled_(other, alpha);
        }
        no_grad(|| self.check_pointwise_write(other))?;
        if !self.result_type(other).can_cast(self.dtype()) {
            return Err(Error::InvalidArgument(
                "cannot cast the result to the destination dtype",
            ));
        }
        let result = self.add_scaled(other, alpha)?.to_dtype(self.dtype())?;
        self.rebase_write(&result, handles)
    }

    pub fn record_add_scalar_<'a>(
        &self,
        other: ScalarValue,
        alpha: ScalarValue,
        handles: impl Iterator<Item = &'a mut Self>,
    ) -> Result<()> {
        self.record_add_(&self.add_scalar_operand(other)?, alpha, handles)
    }

    /// Records the gradient of a CPU copy, including broadcasting and dtype conversion.
    pub fn record_copy_<'a>(
        &self,
        source: &Self,
        handles: impl Iterator<Item = &'a mut Self>,
    ) -> Result<()> {
        if !self.record_write(source) {
            return self.copy_(source);
        }
        no_grad(|| self.check_pointwise_write(source))?;
        let result = source
            .to_dtype(self.dtype())?
            .expand(&signed_sizes(self.shape())?)?;
        self.rebase_write(&result, handles)
    }

    fn record_write(&self, source: &Self) -> bool {
        is_grad_enabled()
            && !self.is_meta()
            && !source.is_meta()
            && self.dtype().is_differentiable()
            && (self.requires_grad() || source.requires_grad())
    }

    fn rebase_write<'a>(
        &self,
        result: &Self,
        handles: impl Iterator<Item = &'a mut Self>,
    ) -> Result<()> {
        let base = self.mutation_base()?;
        if base.is_leaf() && base.requires_grad() {
            let reason = if self.same_cpu_node(&base) {
                "a leaf Variable that requires grad is being used in an in-place operation."
            } else {
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            };
            return Err(Error::InvalidArgument(reason));
        }
        let history = if self.same_cpu_node(&base) {
            result.clone()
        } else {
            let base_layout = base.layout();
            let positions: HashMap<_, _> = (0..base.numel())
                .map(|index| (base_layout.position(index), index))
                .collect();
            let target_layout = self.layout();
            let indices = (0..self.numel())
                .map(|index| {
                    positions
                        .get(&target_layout.position(index))
                        .copied()
                        .and_then(|index| i64::try_from(index).ok())
                        .ok_or(Error::InvalidArgument(
                            "destination view extends outside its differentiable base",
                        ))
                })
                .collect::<Result<Vec<_>>>()?;
            let count = indices.len();
            let indices = Self::new(indices, &[count], false)?;
            let values = if self.is_conj() != base.is_conj() {
                result.conj()
            } else {
                result.clone()
            };
            let original = base.reshape(&[base.numel()])?;
            let values = values.reshape(&[count])?;
            original
                .index_copy(0, &indices, &values)?
                .overwrite_gradient(&original, &values, &indices)
                .reshape(base.shape())?
        };
        let updated = base
            .with_cpu_history(&history, None)
            .unary_gradient(&history, |g| Ok(g.clone()));
        let replacements = handles
            .filter(|handle| handle.shares_storage(&base) && !handle.is_no_grad_view())
            .map(|handle| {
                if handle.dtype() != base.dtype()
                    || handle.layout().negated != base.layout().negated
                {
                    return Err(Error::InvalidArgument(
                        "tracked write through a storage projection is unsupported",
                    ));
                }
                let next = if handle.same_cpu_node(&base) {
                    updated.clone()
                } else {
                    let view = updated
                        .as_strided(
                            handle.shape(),
                            handle.strides(),
                            Some(handle.storage_offset()),
                        )?
                        .storage_view_gradient(&updated);
                    if handle.is_conj() == updated.is_conj() {
                        view
                    } else {
                        view.conj()
                    }
                };
                Ok((handle, next))
            })
            .collect::<Result<Vec<_>>>()?;
        no_grad(|| self.copy_(result))?;
        for (handle, replacement) in replacements {
            *handle = replacement;
        }
        Ok(())
    }

    fn is_no_grad_view(&self) -> bool {
        with_tensor!(
            self,
            |tensor| tensor
                .0
                .view
                .as_ref()
                .is_some_and(|view| view.no_grad_version.is_some()),
            meta | _tensor | false
        )
    }

    pub(super) fn mutation_base(&self) -> Result<Self> {
        with_tensor!(
            self,
            |tensor| {
                let mut node = tensor.0.clone();
                while let Some(view) = &node.view {
                    if view.no_grad_version.is_some() {
                        return Err(Error::InvalidArgument(
                            "in-place write to a view created under no_grad",
                        ));
                    }
                    let parent: Rc<dyn Any> = view.source.clone();
                    node = Rc::downcast(parent).map_err(|_| {
                        Error::InvalidArgument(
                            "tracked write through a dtype projection is unsupported",
                        )
                    })?;
                }
                Ok(CpuTensor(node).into())
            },
            meta | _tensor
                | Err(Error::InvalidArgument(
                    "tracked mutation requires CPU storage"
                ))
        )
    }

    fn same_cpu_node(&self, other: &Self) -> bool {
        with_tensor!(
            self,
            |tensor| tensor.id(),
            meta | _tensor | std::ptr::null()
        ) == with_tensor!(
            other,
            |tensor| tensor.id(),
            meta | _tensor | std::ptr::null()
        )
    }
}
