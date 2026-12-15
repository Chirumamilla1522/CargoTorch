use std::rc::Rc;

use crate::{is_grad_enabled, TensorElement};

use super::{layout::Layout, CpuTensor, Edge};

/// The value a unary pullback depends on.
#[derive(Clone, Copy)]
pub(super) enum UnarySaved {
    Input,
    Output,
    Neither,
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn unary_in_layout(
        &self,
        layout: Layout,
        saved: UnarySaved,
        forward: impl Fn(T) -> T,
        backward: impl Fn(T, T) -> T + 'static,
    ) -> Self {
        let mut values = vec![T::ZERO; layout.len];
        for (index, &input) in self.data().iter().enumerate() {
            values[layout.position(index)] = forward(input);
        }
        let values: Rc<[T]> = values.into();
        if !is_grad_enabled() || !self.requires_grad() {
            return Self::operation_with_layout(values, layout, Vec::new());
        }
        match saved {
            UnarySaved::Input => {
                let input = self.clone();
                let edge = Edge::new(self, move |gradient| {
                    gradient
                        .iter()
                        .zip(input.data().iter())
                        .map(|(&grad, &value)| backward(grad, value))
                        .collect()
                })
                .saving(&[self]);
                Self::operation_with_layout(values, layout, vec![edge])
            }
            UnarySaved::Output => {
                let output = values.clone();
                let output_layout = layout.clone();
                let edge = Edge::new(self, move |gradient| {
                    gradient
                        .iter()
                        .enumerate()
                        .map(|(index, &grad)| backward(grad, output[output_layout.position(index)]))
                        .collect()
                });
                Self::operation_saving_output_layout(values, layout, vec![edge])
            }
            UnarySaved::Neither => {
                let edge = Edge::new(self, move |gradient| {
                    gradient
                        .iter()
                        .map(|&grad| backward(grad, T::ZERO))
                        .collect()
                });
                Self::operation_with_layout(values, layout, vec![edge])
            }
        }
    }
}
