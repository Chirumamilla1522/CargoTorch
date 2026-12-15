use std::rc::Rc;

use super::{CpuTensor, Edge};
use crate::{is_grad_enabled, numel, Error, FloatElement, Result, TensorElement};

/// Numeric padding is symmetric. Each pair is ordered as height, width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dOptions {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// Options for max pooling over the last two dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaxPool2dOptions {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub ceil_mode: bool,
}

impl MaxPool2dOptions {
    pub fn new(kernel_size: [usize; 2]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0, 0],
            dilation: [1, 1],
            ceil_mode: false,
        }
    }
}

impl<T: FloatElement> CpuTensor<T> {
    /// Cross-correlates CHW or NCHW input with OIHW weights on the CPU.
    pub fn conv2d(
        &self,
        weight: &Self,
        bias: Option<&Self>,
        options: Conv2dOptions,
    ) -> Result<Self> {
        let input = SpatialInput::new(self.shape())?;
        let &[out_channels, channels_per_group, height, width] = weight.shape() else {
            return Err(Error::InvalidArgument("conv2d expects rank-4 weights"));
        };
        if options.groups == 0
            || out_channels == 0
            || out_channels % options.groups != 0
            || channels_per_group.checked_mul(options.groups) != Some(input.channels)
        {
            return Err(Error::InvalidArgument(
                "conv2d channels must match groups and weights",
            ));
        }
        if bias.is_some_and(|bias| bias.shape() != [out_channels]) {
            return Err(Error::InvalidArgument(
                "conv2d bias must match output channels",
            ));
        }

        let [height, width] = windows(
            &input,
            [height, width],
            options.stride,
            options.padding,
            options.dilation,
            false,
        )?;
        let shape = input.output_shape(out_channels, height.output, width.output);
        let layout = Rc::new(Convolution {
            input,
            out_channels,
            channels_per_group,
            outputs_per_group: out_channels / options.groups,
            height,
            width,
        });
        let mut values = vec![T::OpMath::ZERO; numel(&shape)?];
        let input_values: &[T] = &self.data();
        let weight_values: &[T] = &weight.data();
        layout.visit(|output, input, kernel| {
            values[output] += input_values[input].to_opmath() * weight_values[kernel].to_opmath();
        });
        if let Some(bias) = bias {
            let bias: &[T] = &bias.data();
            for (channel, plane) in layout.output_planes_mut(&mut values) {
                for value in plane {
                    *value += bias[channel].to_opmath();
                }
            }
        }

        let mut edges = Vec::new();
        if self.requires_grad() {
            let saved_weight = weight.clone();
            let layout = layout.clone();
            let size = self.numel();
            edges.push(Edge::new(self, move |gradient| {
                let saved_weight: &[T] = &saved_weight.data();
                let mut input_grad = vec![T::OpMath::ZERO; size];
                layout.visit(|output, input, kernel| {
                    input_grad[input] +=
                        gradient[output].to_opmath() * saved_weight[kernel].to_opmath();
                });
                input_grad.into_iter().map(T::from_opmath).collect()
            }));
        }
        if weight.requires_grad() {
            let saved_input = self.clone();
            let layout = layout.clone();
            let size = weight.numel();
            edges.push(Edge::new(weight, move |gradient| {
                let saved_input: &[T] = &saved_input.data();
                let mut weight_grad = vec![T::OpMath::ZERO; size];
                layout.visit(|output, input, kernel| {
                    weight_grad[kernel] +=
                        gradient[output].to_opmath() * saved_input[input].to_opmath();
                });
                weight_grad.into_iter().map(T::from_opmath).collect()
            }));
        }
        if let Some(bias) = bias.filter(|bias| bias.requires_grad()) {
            edges.push(Edge::new(bias, move |gradient| {
                let mut bias_grad = vec![T::OpMath::ZERO; out_channels];
                if !gradient.is_empty() {
                    for (index, plane) in gradient
                        .chunks_exact(height.output * width.output)
                        .enumerate()
                    {
                        bias_grad[index % out_channels] += plane
                            .iter()
                            .map(|&value| value.to_opmath())
                            .sum::<T::OpMath>();
                    }
                }
                bias_grad.into_iter().map(T::from_opmath).collect()
            }));
        }
        let edges = edges
            .into_iter()
            .map(|edge| edge.saving(&[self, weight]))
            .collect();
        Ok(Self::operation(
            values.into_iter().map(T::from_opmath).collect(),
            shape,
            edges,
        ))
    }

    /// Pools CHW or NCHW input and routes gradients to each window's maximum.
    pub fn max_pool2d(&self, options: MaxPool2dOptions) -> Result<Self> {
        let input = SpatialInput::new(self.shape())?;
        let [pool_height, pool_width] = options.kernel_size;
        if options.padding[0] > pool_height / 2 || options.padding[1] > pool_width / 2 {
            return Err(Error::InvalidArgument(
                "max_pool2d padding cannot exceed half the kernel size",
            ));
        }
        let [height, width] = windows(
            &input,
            options.kernel_size,
            options.stride.unwrap_or(options.kernel_size),
            options.padding,
            options.dilation,
            options.ceil_mode,
        )?;
        let shape = input.output_shape(input.channels, height.output, width.output);
        let size = numel(&shape)?;
        let mut values = Vec::with_capacity(size);
        let mut winners =
            (is_grad_enabled() && self.requires_grad()).then(|| Vec::with_capacity(size));
        if input.batch != 0 {
            let plane_size = input.height * input.width;
            for (plane_index, plane) in self.data().chunks_exact(plane_size).enumerate() {
                for y in 0..height.output {
                    for x in 0..width.output {
                        let mut maximum = T::NEG_INFINITY;
                        let mut winner = None;
                        for (_, row) in height.coords(y) {
                            for (_, col) in width.coords(x) {
                                let position = row * input.width + col;
                                let value = plane[position];
                                if value > maximum || value.is_nan() || winner.is_none() {
                                    maximum = value;
                                    winner = Some(plane_index * plane_size + position);
                                }
                            }
                        }
                        values.push(maximum);
                        if let Some(indices) = &mut winners {
                            indices.push(winner);
                        }
                    }
                }
            }
        }
        let mut edges = Vec::new();
        if let Some(winners) = winners {
            let size = self.numel();
            edges.push(
                Edge::new(self, move |gradient| {
                    let mut input_grad = vec![T::OpMath::ZERO; size];
                    for (winner, &value) in winners.iter().zip(gradient) {
                        if let Some(index) = winner {
                            input_grad[*index] += value.to_opmath();
                        }
                    }
                    input_grad.into_iter().map(T::from_opmath).collect()
                })
                .saving(&[self]),
            );
        }
        Ok(Self::operation(values.into(), shape, edges))
    }
}

#[derive(Clone, Copy)]
struct SpatialInput {
    batched: bool,
    batch: usize,
    channels: usize,
    height: usize,
    width: usize,
}

impl SpatialInput {
    fn new(shape: &[usize]) -> Result<Self> {
        let (batched, batch, channels, height, width) = match *shape {
            [batch, channels, height, width] => (true, batch, channels, height, width),
            [channels, height, width] => (false, 1, channels, height, width),
            _ => return Err(Error::InvalidArgument("expected CHW or NCHW input")),
        };
        if channels == 0 || height == 0 || width == 0 {
            return Err(Error::InvalidArgument(
                "spatial input requires nonzero channels, height, and width",
            ));
        }
        Ok(Self {
            batched,
            batch,
            channels,
            height,
            width,
        })
    }

    fn output_shape(self, channels: usize, height: usize, width: usize) -> Vec<usize> {
        if self.batched {
            vec![self.batch, channels, height, width]
        } else {
            vec![channels, height, width]
        }
    }
}

#[derive(Clone, Copy)]
struct Window {
    input: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    output: usize,
}

impl Window {
    fn new(
        input: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> Result<Self> {
        if kernel == 0 || stride == 0 || dilation == 0 {
            return Err(Error::InvalidArgument(
                "kernel, stride, and dilation must be positive",
            ));
        }
        let extent = ((kernel - 1).checked_mul(dilation))
            .and_then(|extent| extent.checked_add(1))
            .ok_or(Error::ShapeOverflow)?;
        let right_start = input.checked_add(padding).ok_or(Error::ShapeOverflow)?;
        let padded = right_start
            .checked_add(padding)
            .ok_or(Error::ShapeOverflow)?;
        let offset = if ceil_mode { stride - 1 } else { 0 };
        let span = padded.checked_add(offset).ok_or(Error::ShapeOverflow)?;
        let steps = span.checked_sub(extent).ok_or(Error::InvalidArgument(
            "kernel does not fit the padded input",
        ))? / stride;
        let mut output = steps + 1;
        if ceil_mode && steps * stride >= right_start {
            output -= 1;
        }
        if output == 0 {
            return Err(Error::InvalidArgument(
                "spatial output size must be positive",
            ));
        }
        Ok(Self {
            input,
            kernel,
            stride,
            padding,
            dilation,
            output,
        })
    }

    fn coords(self, index: usize) -> impl Iterator<Item = (usize, usize)> {
        let start = index * self.stride;
        (0..self.kernel).filter_map(move |tap| {
            let coord = (start + self.dilation * tap).checked_sub(self.padding)?;
            (coord < self.input).then_some((tap, coord))
        })
    }
}

fn windows(
    input: &SpatialInput,
    [height, width]: [usize; 2],
    [stride_h, stride_w]: [usize; 2],
    [padding_h, padding_w]: [usize; 2],
    [dilation_h, dilation_w]: [usize; 2],
    ceil_mode: bool,
) -> Result<[Window; 2]> {
    Ok([
        Window::new(
            input.height,
            height,
            stride_h,
            padding_h,
            dilation_h,
            ceil_mode,
        )?,
        Window::new(
            input.width,
            width,
            stride_w,
            padding_w,
            dilation_w,
            ceil_mode,
        )?,
    ])
}

struct Convolution {
    input: SpatialInput,
    out_channels: usize,
    channels_per_group: usize,
    outputs_per_group: usize,
    height: Window,
    width: Window,
}

impl Convolution {
    fn visit(&self, mut visit: impl FnMut(usize, usize, usize)) {
        if self.input.batch == 0 {
            return;
        }
        let input_plane_size = self.input.height * self.input.width;
        let output_plane_size = self.height.output * self.width.output;
        let kernel_plane_size = self.height.kernel * self.width.kernel;

        for batch in 0..self.input.batch {
            for channel in 0..self.out_channels {
                let group = channel / self.outputs_per_group;
                let output_base = (batch * self.out_channels + channel) * output_plane_size;
                for y in 0..self.height.output {
                    for x in 0..self.width.output {
                        let output = output_base + y * self.width.output + x;
                        for kernel_channel in 0..self.channels_per_group {
                            let input_channel = group * self.channels_per_group + kernel_channel;
                            let input_base =
                                (batch * self.input.channels + input_channel) * input_plane_size;
                            let kernel_base = (channel * self.channels_per_group + kernel_channel)
                                * kernel_plane_size;
                            for (kernel_y, input_y) in self.height.coords(y) {
                                for (kernel_x, input_x) in self.width.coords(x) {
                                    let input = input_base + input_y * self.input.width + input_x;
                                    let kernel =
                                        kernel_base + kernel_y * self.width.kernel + kernel_x;
                                    visit(output, input, kernel);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn output_planes_mut<'a, T: 'a>(
        &self,
        values: &'a mut [T],
    ) -> impl Iterator<Item = (usize, &'a mut [T])> {
        let plane = if values.is_empty() {
            1
        } else {
            self.height.output * self.width.output
        };
        let channels = self.out_channels;
        values
            .chunks_exact_mut(plane)
            .enumerate()
            .map(move |(index, plane)| (index % channels, plane))
    }
}
