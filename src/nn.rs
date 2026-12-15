use crate::{numel, CpuTensor, Error, FloatElement, Result};

/// A trainable affine layer with weights shaped [out_features, in_features].
pub struct Linear<T: FloatElement = f32> {
    weight: CpuTensor<T>,
    bias: Option<CpuTensor<T>>,
}

impl<T: FloatElement> Linear<T> {
    /// Initializes a layer with explicit row-major weights and an optional bias.
    pub fn new(
        in_features: usize,
        out_features: usize,
        weights: Vec<T>,
        bias: Option<Vec<T>>,
    ) -> Result<Self> {
        let weight = CpuTensor::new(weights, &[out_features, in_features], true)?;
        let bias = bias
            .map(|values| CpuTensor::new(values, &[out_features], true))
            .transpose()?;
        Self::from_tensors(weight, bias)
    }

    /// Constructs a layer using tensors whose gradient settings are already configured.
    pub fn from_tensors(weight: CpuTensor<T>, bias: Option<CpuTensor<T>>) -> Result<Self> {
        let &[out_features, _] = weight.shape() else {
            return Err(Error::InvalidArgument("linear expects rank-2 weights"));
        };
        if bias
            .as_ref()
            .is_some_and(|bias| bias.shape() != [out_features])
        {
            return Err(Error::InvalidArgument(
                "linear bias must match output features",
            ));
        }
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, input: &CpuTensor<T>) -> Result<CpuTensor<T>> {
        let Some((&features, leading)) = input.shape().split_last() else {
            return Err(Error::InvalidArgument(
                "linear expects at least one dimension",
            ));
        };
        let [out_features, in_features] = self.weight.shape() else {
            return Err(Error::InvalidArgument("linear expects rank-2 weights"));
        };
        if features != *in_features {
            return Err(Error::InvalidArgument(
                "linear input features must match weight columns",
            ));
        }

        let batch = numel(leading)?;
        let weight = self.weight.transpose2d()?;
        let output = input.reshape(&[batch, features])?.matmul(&weight)?;
        let output = match &self.bias {
            Some(bias) if bias.shape() == [*out_features] => output.add(bias)?,
            Some(_) => {
                return Err(Error::InvalidArgument(
                    "linear bias must match output features",
                ))
            }
            None => output,
        };
        let mut shape = leading.to_vec();
        shape.push(*out_features);
        output.reshape(&shape)
    }

    pub fn weight(&self) -> &CpuTensor<T> {
        &self.weight
    }

    pub fn bias(&self) -> Option<&CpuTensor<T>> {
        self.bias.as_ref()
    }

    pub fn parameters_mut(&mut self) -> impl Iterator<Item = &mut CpuTensor<T>> {
        std::iter::once(&mut self.weight).chain(self.bias.iter_mut())
    }
}

pub use crate::tensor::spatial::{Conv2dOptions, MaxPool2dOptions};

/// A 2D convolution with OIHW weights and an optional output-channel bias.
pub struct Conv2d<T: FloatElement = f32> {
    weight: CpuTensor<T>,
    bias: Option<CpuTensor<T>>,
    options: Conv2dOptions,
}

impl<T: FloatElement> Conv2d<T> {
    pub fn from_tensors(
        weight: CpuTensor<T>,
        bias: Option<CpuTensor<T>>,
        options: Conv2dOptions,
    ) -> Result<Self> {
        let &[out_channels, in_group, height, width] = weight.shape() else {
            return Err(Error::InvalidArgument("conv2d expects rank-4 weights"));
        };
        if out_channels == 0 || in_group == 0 || height == 0 || width == 0 {
            return Err(Error::InvalidArgument(
                "conv2d weight dimensions must be positive",
            ));
        }
        if bias
            .as_ref()
            .is_some_and(|bias| bias.shape() != [out_channels])
        {
            return Err(Error::InvalidArgument(
                "conv2d bias must match output channels",
            ));
        }
        Ok(Self {
            weight,
            bias,
            options,
        })
    }

    pub fn forward(&self, input: &CpuTensor<T>) -> Result<CpuTensor<T>> {
        input.conv2d(&self.weight, self.bias.as_ref(), self.options)
    }

    pub fn weight(&self) -> &CpuTensor<T> {
        &self.weight
    }

    pub fn bias(&self) -> Option<&CpuTensor<T>> {
        self.bias.as_ref()
    }

    pub fn parameters_mut(&mut self) -> impl Iterator<Item = &mut CpuTensor<T>> {
        std::iter::once(&mut self.weight).chain(self.bias.iter_mut())
    }
}
