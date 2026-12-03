use std::collections::HashSet;

use crate::{Error, Result, Tensor};

/// Stochastic gradient descent with a fixed learning rate.
pub struct Sgd {
    learning_rate: f32,
}

impl Sgd {
    pub fn new(learning_rate: f32) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(Error::InvalidArgument(
                "learning rate must be finite and nonnegative",
            ));
        }
        Ok(Self { learning_rate })
    }

    /// Replaces each updated parameter with a fresh leaf. Existing clones and graphs
    /// keep their original parameter values and gradient slots. Clear gradients
    /// before the next training step to prevent accumulation across steps.
    pub fn step<'a>(&self, parameters: impl IntoIterator<Item = &'a mut Tensor>) -> Result<()> {
        let parameters: Vec<_> = parameters.into_iter().collect();
        let mut seen = HashSet::new();
        for parameter in &parameters {
            if !parameter.is_leaf() || !parameter.requires_grad() {
                return Err(Error::InvalidArgument("SGD expects trainable leaf tensors"));
            }
            if !seen.insert(parameter.id()) {
                return Err(Error::InvalidArgument(
                    "SGD received the same parameter twice",
                ));
            }
        }

        for parameter in parameters {
            if let Some(gradient) = parameter.grad() {
                let data = parameter
                    .data()
                    .iter()
                    .zip(&gradient)
                    .map(|(&value, &grad)| value - self.learning_rate * grad)
                    .collect();
                *parameter = parameter.with_updated_data(data, gradient);
            }
        }
        Ok(())
    }
}
