use std::rc::Rc;

use crate::{
    numel, Complex, Error, FloatElement, FloatMath, NumericElement, Result, TensorElement,
};

use super::{
    broadcast_index, broadcast_shape, broadcast_strides, layout::Layout, CpuTensor, Edge,
    SavedVersion, Storage,
};

impl<T: TensorElement> CpuTensor<T> {
    pub fn is_conj(&self) -> bool {
        self.0.layout.conjugated
    }

    /// Returns a storage-sharing view with the imaginary sign inverted.
    pub fn conj(&self) -> Self {
        if !T::DTYPE.is_complex() {
            return self.clone();
        }
        let mut layout = self.0.layout.clone();
        layout.conjugated = !layout.conjugated;
        self.storage_view_with_transform(layout, |gradient| {
            gradient.iter().map(|&value| value.conjugate()).collect()
        })
    }

    /// Materializes the logical values if this tensor has a pending conjugation.
    pub fn resolve_conj(&self) -> Self {
        if self.is_conj() {
            self.clone_tensor()
        } else {
            self.clone()
        }
    }

    pub fn conj_physical(&self) -> Self {
        if T::DTYPE.is_complex() {
            self.conj().clone_tensor()
        } else {
            self.clone()
        }
    }

    pub fn conj_physical_(&self) -> Result<()> {
        self.check_grad_for_write(false)?;
        if !T::DTYPE.is_complex() {
            return self.0.storage.bump_version();
        }
        self.check_write_layout()?;
        self.update_values(|value, _| value.conjugate())
    }
}

impl<T: NumericElement> CpuTensor<T> {
    /// Computes the vector dot product with conjugation of the first operand.
    pub fn vdot(&self, other: &Self) -> Result<Self> {
        if self.shape().len() != 1 || other.shape().len() != 1 {
            return Err(Error::InvalidArgument("vdot requires vectors"));
        }
        self.conj().matmul(other)
    }
}

impl<R: FloatElement> CpuTensor<Complex<R>>
where
    Complex<R>: NumericElement,
{
    /// Combines broadcastable real and imaginary tensors of the same dtype.
    pub fn from_components(real: &CpuTensor<R>, imag: &CpuTensor<R>) -> Result<Self> {
        let shape = broadcast_shape(real.shape(), imag.shape())?;
        let count = numel(&shape)?;
        let strides = |input: &CpuTensor<R>| {
            if count == 0 {
                Vec::new()
            } else {
                broadcast_strides(input.shape(), shape.len())
            }
        };
        let real_strides = strides(real);
        let imag_strides = strides(imag);
        let values = if count == 0 {
            Vec::new()
        } else {
            let real: &[R] = &real.data();
            let imag: &[R] = &imag.data();
            (0..count)
                .map(|i| {
                    Complex::new(
                        real[broadcast_index(i, &shape, &real_strides)],
                        imag[broadcast_index(i, &shape, &imag_strides)],
                    )
                })
                .collect()
        };
        let edge = |input: &CpuTensor<R>, strides: Vec<usize>, component: fn(Complex<R>) -> R| {
            let shape = shape.clone();
            let size = input.numel();
            Edge::cast(input, move |upstream: &[Complex<R>]| {
                let mut result = vec![R::OpMath::ZERO; size];
                for (index, &value) in upstream.iter().enumerate() {
                    result[broadcast_index(index, &shape, &strides)] +=
                        component(value).to_opmath();
                }
                result.into_iter().map(R::from_opmath).collect()
            })
        };
        let edges = vec![
            edge(real, real_strides, |value| value.re),
            edge(imag, imag_strides, |value| value.im),
        ];
        Ok(Self::operation(values.into(), shape, edges))
    }

    /// Returns a storage-sharing view of the real component.
    pub fn real(&self) -> Result<CpuTensor<R>> {
        self.component_view(false)
    }

    /// Returns a storage-sharing view of the imaginary component.
    pub fn imag(&self) -> Result<CpuTensor<R>> {
        self.component_view(true)
    }

    fn component_view(&self, imaginary: bool) -> Result<CpuTensor<R>> {
        let layout = self.0.layout.component_layout(imaginary)?;
        Ok(
            self.typed_storage_view(self.component_storage()?, layout, move |gradient| {
                gradient
                    .iter()
                    .copied()
                    .map(|part| {
                        if imaginary {
                            Complex::new(R::ZERO, part)
                        } else {
                            Complex::new(part, R::ZERO)
                        }
                    })
                    .collect()
            }),
        )
    }

    /// Views each complex element as an adjacent pair of real scalars.
    pub fn view_as_real(&self) -> Result<CpuTensor<R>> {
        let layout = self.0.layout.real_pair_layout()?;
        Ok(
            self.typed_storage_view(self.component_storage()?, layout, |gradient| {
                gradient
                    .chunks_exact(2)
                    .map(|pair| Complex::new(pair[0], pair[1]))
                    .collect()
            }),
        )
    }

    fn component_storage(&self) -> Result<Rc<Storage<R>>> {
        if let Some(source) = self.0.storage.projection_source() {
            return Ok(source);
        }
        let len = self
            .0
            .storage
            .len()
            .checked_mul(2)
            .ok_or(Error::ShapeOverflow)?;
        Ok(self.0.storage.project(
            len,
            |source| {
                source
                    .iter()
                    .flat_map(|value| [value.re, value.im])
                    .collect()
            },
            |source, projected| {
                for (value, pair) in source.iter_mut().zip(projected.chunks_exact(2)) {
                    *value = Complex::new(pair[0], pair[1]);
                }
            },
        ))
    }

    pub fn abs(&self) -> CpuTensor<R> {
        let values = self.data().iter().map(|&value| value.abs()).collect();
        let input = self.clone();
        let edge = Edge::cast(self, move |gradient: &[R]| {
            input
                .data()
                .iter()
                .zip(gradient)
                .map(|(&value, &grad)| {
                    let re = value.re.to_opmath();
                    let im = value.im.to_opmath();
                    let magnitude = re.hypot(im);
                    if magnitude == R::OpMath::ZERO {
                        Complex::new(R::ZERO, R::ZERO)
                    } else {
                        let re = R::from_opmath(re / magnitude);
                        let im = R::from_opmath(im / magnitude);
                        Complex::new(re * grad, im * grad)
                    }
                })
                .collect()
        })
        .saving_versions(&[&SavedVersion::new(&self.0.storage)]);
        CpuTensor::operation(values, self.shape().to_vec(), vec![edge])
    }

    pub fn exp(&self) -> Self {
        let values: Rc<[_]> = self.data().iter().map(|&value| value.exp()).collect();
        let output = values.clone();
        let edge = Edge::new(self, move |gradient| {
            output
                .iter()
                .zip(gradient)
                .map(|(&value, &grad)| grad * value.conj())
                .collect()
        });
        Self::operation_saving_output(values, self.shape().to_vec(), edge)
    }

    pub fn log(&self) -> Self {
        let values = self.data().iter().map(|&value| value.ln()).collect();
        let input = self.clone();
        let edge = Edge::new(self, move |gradient| {
            input
                .data()
                .iter()
                .zip(gradient)
                .map(|(&value, &grad)| grad / value.conj())
                .collect()
        })
        .saving(&[self]);
        Self::operation(values, self.shape().to_vec(), vec![edge])
    }
}

fn component_strides(strides: &[usize]) -> Result<Vec<usize>> {
    strides
        .iter()
        .map(|stride| stride.checked_mul(2).ok_or(Error::ShapeOverflow))
        .collect()
}

impl<R: FloatElement> CpuTensor<R>
where
    Complex<R>: NumericElement,
{
    /// Reinterprets real pairs as complex elements with the same backing storage.
    pub fn view_as_complex(&self) -> Result<CpuTensor<Complex<R>>> {
        let layout = self.0.layout.complex_pair_layout()?;
        let storage = self.0.storage.projection_source().unwrap_or_else(|| {
            self.0.storage.project(
                self.0.storage.len() / 2,
                |source| {
                    source
                        .chunks_exact(2)
                        .map(|pair| Complex::new(pair[0], pair[1]))
                        .collect()
                },
                |source, projected| {
                    for (pair, value) in source.chunks_exact_mut(2).zip(projected) {
                        pair.copy_from_slice(&[value.re, value.im]);
                    }
                },
            )
        });
        Ok(self.typed_storage_view(storage, layout, |gradient| {
            gradient
                .iter()
                .flat_map(|value| [value.re, value.im])
                .collect()
        }))
    }
}

impl Layout {
    pub(super) fn component_layout(&self, imaginary: bool) -> Result<Self> {
        let offset = self
            .offset
            .checked_mul(2)
            .and_then(|offset| offset.checked_add(usize::from(imaginary)))
            .ok_or(Error::ShapeOverflow)?;
        let mut layout = Layout::strided(
            self.shape.clone(),
            component_strides(&self.strides)?,
            offset,
            self.len,
        );
        layout.negated = self.negated ^ (imaginary && self.conjugated);
        Ok(layout)
    }

    pub(super) fn real_pair_layout(&self) -> Result<Self> {
        if self.conjugated {
            return Err(Error::InvalidArgument(
                "view_as_real requires resolved conjugation",
            ));
        }
        let mut shape = self.shape.clone();
        shape.push(2);
        let mut strides = component_strides(&self.strides)?;
        strides.push(1);
        let offset = self.offset.checked_mul(2).ok_or(Error::ShapeOverflow)?;
        let len = numel(&shape)?;
        let mut layout = Layout::strided(shape, strides, offset, len);
        layout.negated = self.negated;
        Ok(layout)
    }

    pub(super) fn complex_pair_layout(&self) -> Result<Self> {
        let Some((&2, shape)) = self.shape.split_last() else {
            return Err(Error::InvalidArgument(
                "view_as_complex requires a trailing size-two axis",
            ));
        };
        let Some((&1, strides)) = self.strides.split_last() else {
            return Err(Error::InvalidArgument(
                "view_as_complex requires trailing stride one",
            ));
        };
        if self.offset & 1 != 0 || strides.iter().any(|stride| stride & 1 != 0) {
            return Err(Error::InvalidArgument(
                "view_as_complex requires even leading strides and offset",
            ));
        }
        let strides = strides.iter().map(|stride| stride / 2).collect();
        let mut layout = Layout::strided(shape.to_vec(), strides, self.offset / 2, self.len / 2);
        layout.negated = self.negated;
        Ok(layout)
    }
}
