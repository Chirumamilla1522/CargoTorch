use std::rc::Rc;

use super::{accumulate, Edge, Tensor};
use crate::{numel, Error, Result};

impl Tensor {
    /// Normalizes each trailing group and optionally applies elementwise weight and bias.
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: f32,
    ) -> Result<Self> {
        if normalized_shape.is_empty() || !self.shape().ends_with(normalized_shape) {
            return Err(Error::InvalidArgument(
                "layer_norm requires a matching nonempty trailing shape",
            ));
        }
        if [weight, bias]
            .into_iter()
            .flatten()
            .any(|tensor| tensor.shape() != normalized_shape)
        {
            return Err(Error::InvalidArgument(
                "layer_norm weight and bias must match normalized shape",
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument(
                "layer_norm epsilon must be finite and nonnegative",
            ));
        }

        let size = self.data().len();
        let width = numel(normalized_shape)?;
        let mut normalized = Vec::with_capacity(size);
        let mut inverse_stdev = Vec::new();
        let mut output = Vec::with_capacity(size);
        if width != 0 {
            let count = width as f64;
            for row in self.data().chunks_exact(width) {
                let mean = row.iter().map(|&value| f64::from(value)).sum::<f64>() / count;
                let variance = row
                    .iter()
                    .map(|&value| (f64::from(value) - mean).powi(2))
                    .sum::<f64>()
                    / count;
                let inverse = 1.0 / (variance + f64::from(eps)).sqrt();
                inverse_stdev.push(inverse as f32);
                for (index, &value) in row.iter().enumerate() {
                    let value = ((f64::from(value) - mean) * inverse) as f32;
                    normalized.push(value);
                    let weighted = weight.map_or(value, |weight| value * weight.data()[index]);
                    output.push(bias.map_or(weighted, |bias| weighted + bias.data()[index]));
                }
            }
        }
        let normalized: Rc<[f32]> = normalized.into();
        let mut edges = Vec::new();
        if self.requires_grad() {
            let weight = weight.cloned();
            let normalized = normalized.clone();
            edges.push(Edge::new(self, move |upstream| {
                let weight = weight.as_ref().map(Tensor::data);
                let mut output = Vec::with_capacity(size);
                if width != 0 {
                    let count = width as f32;
                    for ((gradient, normalized), &inverse) in upstream
                        .chunks_exact(width)
                        .zip(normalized.chunks_exact(width))
                        .zip(&inverse_stdev)
                    {
                        let scaled =
                            |(index, &grad)| weight.map_or(grad, |weight| grad * weight[index]);
                        let row = gradient.iter().enumerate().map(scaled);
                        let mean = row.clone().sum::<f32>() / count;
                        let correlation = row
                            .clone()
                            .zip(normalized)
                            .map(|(g, &x)| g * x)
                            .sum::<f32>()
                            / count;
                        output.extend(
                            row.zip(normalized)
                                .map(|(g, &x)| inverse * (g - mean - x * correlation)),
                        );
                    }
                }
                output
            }));
        }
        if let Some(weight) = weight.filter(|tensor| tensor.requires_grad()) {
            edges.push(Edge::new(weight, move |upstream| {
                let mut gradient = vec![0.0; width];
                if width != 0 {
                    for (upstream, normalized) in upstream
                        .chunks_exact(width)
                        .zip(normalized.chunks_exact(width))
                    {
                        for ((grad, &up), &value) in
                            gradient.iter_mut().zip(upstream).zip(normalized)
                        {
                            *grad += up * value;
                        }
                    }
                }
                gradient
            }));
        }
        if let Some(bias) = bias.filter(|tensor| tensor.requires_grad()) {
            edges.push(Edge::new(bias, move |upstream| {
                let mut gradient = vec![0.0; width];
                if width != 0 {
                    for row in upstream.chunks_exact(width) {
                        accumulate(&mut gradient, row);
                    }
                }
                gradient
            }));
        }
        Ok(Self::operation(output.into(), self.shape().to_vec(), edges))
    }
}
