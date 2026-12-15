use std::collections::HashSet;

use crate::{CpuTensor, Error, NumericElement, Result};

/// Stochastic gradient descent with a fixed learning rate.
pub struct Sgd {
    learning_rate: f64,
}

impl Sgd {
    pub fn new(learning_rate: impl Into<f64>) -> Result<Self> {
        let learning_rate = learning_rate.into();
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(Error::InvalidArgument(
                "learning rate must be finite and nonnegative",
            ));
        }
        Ok(Self { learning_rate })
    }

    /// Updates parameter storage in place under no-grad semantics.
    /// Clear gradients before the next training step to prevent accumulation across steps.
    pub fn step<'a, T: NumericElement>(
        &self,
        parameters: impl IntoIterator<Item = &'a mut CpuTensor<T>>,
    ) -> Result<()> {
        let parameters: Vec<_> = parameters.into_iter().collect();
        let mut seen = HashSet::new();
        for parameter in &parameters {
            if !parameter.is_leaf() {
                return Err(Error::InvalidArgument("SGD expects leaf tensors"));
            }
            if !seen.insert(parameter.id()) {
                return Err(Error::InvalidArgument(
                    "SGD received the same parameter twice",
                ));
            }
            if parameter.has_grad() {
                parameter.check_write_layout()?;
            }
        }

        for parameter in parameters {
            if let Some(gradient) = parameter.grad() {
                parameter.sgd_update(&gradient, self.learning_rate)?;
            }
        }
        Ok(())
    }
}
