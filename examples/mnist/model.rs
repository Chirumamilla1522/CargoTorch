use std::fs;

use rutorch::{
    checkpoint::Checkpoint,
    nn::{Conv2d, Conv2dOptions, Linear, MaxPool2dOptions},
    Tensor,
};

use crate::{CommandResult, CLASSES, FEATURES};

enum Features {
    Affine(Linear),
    Convolution { conv: Conv2d, flattened: usize },
}

pub struct Classifier {
    features: Features,
    output: Linear,
}

impl Classifier {
    pub fn load(path: &str, train: bool) -> CommandResult<Self> {
        let bytes = fs::read(path)?;
        let checkpoint = Checkpoint::from_bytes(&bytes)?;
        let (features, output_input) = if checkpoint.contains("conv.weight") {
            let weight = checkpoint.tensor("conv.weight", train)?;
            let &[channels, 1, 3, 3] = weight.shape() else {
                return Err("conv.weight must have shape [channels, 1, 3, 3]".into());
            };
            let flattened = channels
                .checked_mul(14 * 14)
                .ok_or("CNN feature count overflows")?;
            let options = Conv2dOptions {
                padding: [1, 1],
                ..Default::default()
            };
            let conv = Conv2d::from_tensors(
                weight,
                Some(checkpoint.tensor("conv.bias", train)?),
                options,
            )?;
            (Features::Convolution { conv, flattened }, flattened)
        } else {
            let weight = checkpoint.tensor("hidden.weight", train)?;
            let &[hidden, FEATURES] = weight.shape() else {
                return Err(
                    format!("hidden.weight must have shape [hidden_size, {FEATURES}]").into(),
                );
            };
            let layer =
                Linear::from_tensors(weight, Some(checkpoint.tensor("hidden.bias", train)?))?;
            (Features::Affine(layer), hidden)
        };

        let weight = checkpoint.tensor("output.weight", train)?;
        if output_input == 0 || weight.shape() != [CLASSES, output_input] {
            return Err(format!(
                "output.weight must have shape [10, {output_input}] with nonzero input features"
            )
            .into());
        }

        let output = Linear::from_tensors(weight, Some(checkpoint.tensor("output.bias", train)?))?;
        Ok(Self { features, output })
    }

    pub fn forward(&self, batch: &Tensor) -> rutorch::Result<Tensor> {
        let features = match &self.features {
            Features::Affine(hidden) => hidden.forward(batch)?.relu(),
            Features::Convolution { conv, flattened } => {
                let batch_size = batch.shape()[0];
                let images = batch.reshape(&[batch_size, 1, 28, 28])?;
                conv.forward(&images)?
                    .relu()
                    .max_pool2d(MaxPool2dOptions::new([2, 2]))?
                    .reshape(&[batch_size, *flattened])?
            }
        };
        self.output.forward(&features)
    }

    pub fn named_parameters(&self) -> [(&'static str, &Tensor); 4] {
        let (name, weight, bias) = match &self.features {
            Features::Affine(layer) => (
                ["hidden.weight", "hidden.bias"],
                layer.weight(),
                layer.bias(),
            ),
            Features::Convolution { conv, .. } => {
                (["conv.weight", "conv.bias"], conv.weight(), conv.bias())
            }
        };
        [
            (name[0], weight),
            (name[1], bias.expect("the classifier has bias")),
            ("output.weight", self.output.weight()),
            (
                "output.bias",
                self.output.bias().expect("the classifier has bias"),
            ),
        ]
    }

    pub fn parameters_mut(&mut self) -> impl Iterator<Item = &mut Tensor> {
        let parameters = match &mut self.features {
            Features::Affine(layer) => parameters(layer.parameters_mut()),
            Features::Convolution { conv, .. } => parameters(conv.parameters_mut()),
        };
        parameters.into_iter().chain(self.output.parameters_mut())
    }
}

fn parameters<'a>(mut iter: impl Iterator<Item = &'a mut Tensor>) -> [&'a mut Tensor; 2] {
    [
        iter.next().expect("the classifier has weights"),
        iter.next().expect("the classifier has bias"),
    ]
}
