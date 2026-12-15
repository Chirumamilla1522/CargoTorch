use std::rc::Rc;

use super::{CpuTensor, Edge};
use crate::{numel, Error, FloatElement, NumericMath, Result, TensorElement};

impl<T: FloatElement> CpuTensor<T> {
    /// Normalizes each trailing group and optionally applies elementwise weight and bias.
    pub fn layer_norm(
        &self,
        normalized_shape: &[usize],
        weight: Option<&Self>,
        bias: Option<&Self>,
        eps: impl Into<f64>,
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
        let eps = eps.into();
        if !eps.is_finite() || eps < 0.0 {
            return Err(Error::InvalidArgument(
                "layer_norm epsilon must be finite and nonnegative",
            ));
        }

        let size = self.numel();
        let width = numel(normalized_shape)?;
        let mut normalized = Vec::with_capacity(size);
        let mut inverse_stdev = Vec::new();
        let mut output = Vec::with_capacity(size);
        let weight_values = weight.map(Self::data);
        let bias_values = bias.map(Self::data);
        let weight_values = weight_values.as_deref();
        let bias_values = bias_values.as_deref();
        if width != 0 {
            let count = width as f64;
            for row in self.data().chunks_exact(width) {
                let mean = row
                    .iter()
                    .map(|&value| Into::<f64>::into(value))
                    .sum::<f64>()
                    / count;
                let variance = row
                    .iter()
                    .map(|&value| (Into::<f64>::into(value) - mean).powi(2))
                    .sum::<f64>()
                    / count;
                let inverse = 1.0 / (variance + eps).sqrt();
                inverse_stdev.push(T::OpMath::from_f64(inverse));
                for (index, &value) in row.iter().enumerate() {
                    let value = T::OpMath::from_f64((Into::<f64>::into(value) - mean) * inverse);
                    normalized.push(value);
                    let weighted =
                        weight_values.map_or(value, |weight| value * weight[index].to_opmath());
                    output.push(T::from_opmath(
                        bias_values.map_or(weighted, |bias| weighted + bias[index].to_opmath()),
                    ));
                }
            }
        }
        let normalized: Rc<[T::OpMath]> = normalized.into();
        let mut edges = Vec::new();
        if self.requires_grad() {
            let weight = weight.cloned();
            let normalized = normalized.clone();
            edges.push(Edge::new(self, move |upstream| {
                let weight = weight.as_ref().map(Self::data);
                let weight = weight.as_deref();
                let mut output = Vec::with_capacity(size);
                if width != 0 {
                    let count = T::OpMath::from_f64(width as f64);
                    for ((gradient, normalized), &inverse) in upstream
                        .chunks_exact(width)
                        .zip(normalized.chunks_exact(width))
                        .zip(&inverse_stdev)
                    {
                        let scaled = |(index, &grad): (usize, &T)| {
                            let grad = grad.to_opmath();
                            weight.map_or(grad, |weight| grad * weight[index].to_opmath())
                        };
                        let row = gradient.iter().enumerate().map(scaled);
                        let mean = row.clone().sum::<T::OpMath>() / count;
                        let correlation = row
                            .clone()
                            .zip(normalized)
                            .map(|(g, &x)| g * x)
                            .sum::<T::OpMath>()
                            / count;
                        output.extend(
                            row.zip(normalized).map(|(g, &x)| {
                                T::from_opmath(inverse * (g - mean - x * correlation))
                            }),
                        );
                    }
                }
                output
            }));
        }
        if let Some(weight) = weight.filter(|tensor| tensor.requires_grad()) {
            edges.push(Edge::new(weight, move |upstream| {
                let mut gradient = vec![T::OpMath::ZERO; width];
                if width != 0 {
                    for (upstream, normalized) in upstream
                        .chunks_exact(width)
                        .zip(normalized.chunks_exact(width))
                    {
                        for ((grad, &up), &value) in
                            gradient.iter_mut().zip(upstream).zip(normalized)
                        {
                            *grad += up.to_opmath() * value;
                        }
                    }
                }
                gradient.into_iter().map(T::from_opmath).collect()
            }));
        }
        if let Some(bias) = bias.filter(|tensor| tensor.requires_grad()) {
            edges.push(Edge::new(bias, move |upstream| {
                let mut gradient = vec![T::OpMath::ZERO; width];
                if width != 0 {
                    for row in upstream.chunks_exact(width) {
                        for (value, &upstream) in gradient.iter_mut().zip(row) {
                            *value += upstream.to_opmath();
                        }
                    }
                }
                gradient.into_iter().map(T::from_opmath).collect()
            }));
        }
        let saved: Vec<_> = [Some(self), weight, bias].into_iter().flatten().collect();
        let edges = edges.into_iter().map(|edge| edge.saving(&saved)).collect();
        Ok(Self::operation(output.into(), self.shape().to_vec(), edges))
    }
}
