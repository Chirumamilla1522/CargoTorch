//! Single-process tensor owner for the Python dispatcher parity driver.

mod batch2;
mod registry;
mod wire;

use std::collections::HashMap;
use std::io::{self, BufRead, Write};

use rutorch::{no_grad, DType, Device, ScalarValue, TypedTensor};
use wire::{dtype, dtype_name, flag, join, list, message, optional, parse, scalar, scalar_text};

type Unary = fn(&TypedTensor) -> rutorch::Result<TypedTensor>;
type Binary = fn(&TypedTensor, &TypedTensor) -> rutorch::Result<TypedTensor>;
type Scalar = fn(&TypedTensor, ScalarValue) -> rutorch::Result<TypedTensor>;
type Reduce =
    fn(&TypedTensor, Option<&[isize]>, bool, Option<DType>) -> rutorch::Result<TypedTensor>;
type AxisReduce = fn(&TypedTensor, &[isize], bool) -> rutorch::Result<TypedTensor>;
type TruthReduce = fn(&TypedTensor, Option<&[isize]>, bool) -> rutorch::Result<TypedTensor>;

enum Kernel {
    Add,
    AddInPlace,
    AddOut,
    AddScalar,
    AddScalarInPlace,
    AddScalarOut,
    Clone,
    Conj,
    Contiguous,
    Copy,
    Detach,
    EmptyStrided,
    Expand,
    Factory(i64),
    Full,
    FullLike,
    Like(i64),
    Matmul,
    MatmulOut,
    Mean,
    Permute,
    Prod,
    ProdDim,
    Reshape,
    ResolveConj,
    Select,
    Slice,
    Sub,
    SubScalar,
    Sum,
    SumDims,
    SumDimsOut,
    SumOut,
    ToDType,
    ToDevice,
    Transpose,
    TransposeInPlace,
    Unsqueeze,
    View,
    Zero,
    Unary(Unary),
    Binary(Binary),
    Scalar(Scalar),
    Reduce(Reduce),
    AxisReduce(AxisReduce),
    TruthReduce(TruthReduce),
    Batch2(batch2::Kernel),
}

enum DispatchOutput<'a> {
    New(TypedTensor),
    Existing(&'a str),
    Updated(&'a str, TypedTensor),
    Many(Vec<TypedTensor>),
}

struct Session {
    tensors: HashMap<usize, TypedTensor>,
    next_id: usize,
}

type Reply = Result<String, String>;

impl Session {
    fn tensor(&self, id: &str) -> Result<&TypedTensor, String> {
        self.tensors
            .get(&parse(id)?)
            .ok_or_else(|| "unknown tensor handle".into())
    }

    fn save(&mut self, tensor: TypedTensor) -> Reply {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or("too many tensor handles")?;
        let reply = description(id, &tensor);
        self.tensors.insert(id, tensor);
        Ok(reply)
    }

    fn dispatch(&mut self, name: &str, record_grad: bool, args: &[&str]) -> Reply {
        let Some(kernel) = registry::lookup(name) else {
            return Err(format!("missing\t{name}"));
        };
        let evaluate = || self.evaluate(kernel, args);
        match if record_grad {
            evaluate()
        } else {
            no_grad(evaluate)
        }? {
            DispatchOutput::New(tensor) => self.save(tensor),
            DispatchOutput::Existing(id) => Ok(description(id, self.tensor(id)?)),
            DispatchOutput::Updated(id, tensor) => {
                let reply = description(id, &tensor);
                self.tensors.insert(parse(id)?, tensor);
                Ok(reply)
            }
            DispatchOutput::Many(tensors) => {
                self.next_id
                    .checked_add(tensors.len())
                    .ok_or("too many tensor handles")?;
                let descriptions = tensors
                    .into_iter()
                    .map(|tensor| self.save(tensor))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(format!("many\t{}", descriptions.join(";")))
            }
        }
    }

    fn evaluate<'a>(
        &mut self,
        kernel: Kernel,
        args: &[&'a str],
    ) -> Result<DispatchOutput<'a>, String> {
        let result = match (kernel, args) {
            (Kernel::Add, [left, right, scale @ ..]) => self
                .tensor(left)?
                .add_scaled(self.tensor(right)?, alpha(scale)?),
            (Kernel::AddScalar, [left, right, scale @ ..]) => {
                self.tensor(left)?.add_scalar(scalar(right)?, alpha(scale)?)
            }
            (Kernel::AddInPlace, [destination, source, scale @ ..]) => {
                let dest = self.tensor(destination)?.clone();
                let source = self.tensor(source)?.clone();
                dest.record_add_(&source, alpha(scale)?, self.tensors.values_mut())
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::AddScalarInPlace, [destination, source, scale @ ..]) => {
                let dest = self.tensor(destination)?.clone();
                dest.record_add_scalar_(scalar(source)?, alpha(scale)?, self.tensors.values_mut())
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::AddOut, [left, right, destination, scale @ ..]) => {
                return self.output(destination, |out| {
                    self.tensor(left)?
                        .add_scaled_out(self.tensor(right)?, alpha(scale)?, out)
                        .map_err(message)
                });
            }
            (Kernel::AddScalarOut, [left, right, destination, scale @ ..]) => {
                return self.output(destination, |out| {
                    self.tensor(left)?
                        .add_scalar_out(scalar(right)?, alpha(scale)?, out)
                        .map_err(message)
                });
            }
            (Kernel::Clone, [input]) => Ok(self.tensor(input)?.clone_tensor()),
            (Kernel::Conj, [input]) => Ok(self.tensor(input)?.conj()),
            (Kernel::ResolveConj, [input]) => Ok(self.tensor(input)?.resolve_conj()),
            (Kernel::Contiguous, [input]) => {
                let tensor = self.tensor(input)?;
                if tensor.is_contiguous() {
                    return Ok(DispatchOutput::Existing(input));
                }
                Ok(tensor.contiguous())
            }
            (Kernel::Copy, [destination, source]) => {
                let dest = self.tensor(destination)?.clone();
                let source = self.tensor(source)?.clone();
                dest.record_copy_(&source, self.tensors.values_mut())
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::Detach, [input]) => Ok(self.tensor(input)?.detach()),
            (Kernel::Factory(fill), [shape, kind, device, tracked]) => TypedTensor::full(
                &list(shape)?,
                ScalarValue::Integer(fill),
                dtype(kind)?,
                parse(device)?,
                flag(tracked)?,
            ),
            (Kernel::Full, [shape, fill, kind, device, tracked]) => TypedTensor::full(
                &list(shape)?,
                scalar(fill)?,
                dtype(kind)?,
                parse(device)?,
                flag(tracked)?,
            ),
            (Kernel::EmptyStrided, [shape, strides, kind, device, tracked]) => {
                TypedTensor::empty_strided(
                    &list(shape)?,
                    &list(strides)?,
                    dtype(kind)?,
                    parse(device)?,
                    flag(tracked)?,
                )
            }
            (Kernel::Like(fill), [input, kind, device, tracked]) => like(
                self.tensor(input)?,
                ScalarValue::Integer(fill),
                kind,
                device,
                tracked,
            )?,
            (Kernel::FullLike, [input, fill, kind, device, tracked]) => {
                like(self.tensor(input)?, scalar(fill)?, kind, device, tracked)?
            }
            (Kernel::Expand, [input, shape]) => self.tensor(input)?.expand(&list(shape)?),
            (Kernel::Matmul, [left, right]) => self.tensor(left)?.matmul(self.tensor(right)?),
            (Kernel::MatmulOut, [left, right, destination]) => {
                return self.output(destination, |out| {
                    self.tensor(left)?
                        .matmul_out(self.tensor(right)?, out)
                        .map_err(message)
                });
            }
            (Kernel::Mean, [input, kind @ ..]) => {
                self.tensor(input)?
                    .mean_dims(None, false, optional_dtype(kind)?)
            }
            (Kernel::Permute, [input, dims]) => self.tensor(input)?.permute(&list(dims)?),
            (Kernel::Prod, [input, kind @ ..]) => self.tensor(input)?.prod(optional_dtype(kind)?),
            (Kernel::ProdDim, [input, dim, keepdim, kind @ ..]) => {
                self.tensor(input)?
                    .prod_dim(parse(dim)?, flag(keepdim)?, optional_dtype(kind)?)
            }
            (Kernel::Reshape, [input, dims]) => self.tensor(input)?.reshape_inferred(&list(dims)?),
            (Kernel::Select, [input, dim, index]) => {
                self.tensor(input)?.select(parse(dim)?, parse(index)?)
            }
            (Kernel::Slice, [input, dim, start, end, step]) => self.tensor(input)?.slice(
                parse(dim)?,
                optional(start, parse)?,
                optional(end, parse)?,
                parse(step)?,
            ),
            (Kernel::Sub, [left, right, scale @ ..]) => self
                .tensor(left)?
                .sub_scaled(self.tensor(right)?, alpha(scale)?),
            (Kernel::SubScalar, [left, right, scale @ ..]) => {
                self.tensor(left)?.sub_scalar(scalar(right)?, alpha(scale)?)
            }
            (Kernel::Sum, [input]) => self.tensor(input)?.sum(),
            (Kernel::Sum, [input, kind]) => {
                self.tensor(input)?
                    .sum_dims(None, false, optional(kind, dtype)?)
            }
            (Kernel::SumDims, [input, dims, keepdim, kind @ ..]) => self.tensor(input)?.sum_dims(
                Some(&list(dims)?),
                flag(keepdim)?,
                optional_dtype(kind)?,
            ),
            (Kernel::SumOut, [input, destination, kind @ ..]) => {
                return self.output(destination, |out| {
                    self.tensor(input)?
                        .sum_out(optional_dtype(kind)?, out)
                        .map_err(message)
                });
            }
            (Kernel::SumDimsOut, [input, dims, keepdim, destination, kind @ ..]) => {
                return self.output(destination, |out| {
                    self.tensor(input)?
                        .sum_dims_out(
                            Some(&list(dims)?),
                            flag(keepdim)?,
                            optional_dtype(kind)?,
                            out,
                        )
                        .map_err(message)
                });
            }
            (Kernel::ToDType, [input, kind]) => return self.convert(input, kind, None, false),
            (Kernel::ToDType, [input, kind, copy]) => {
                return self.convert(input, kind, None, flag(copy)?)
            }
            (Kernel::ToDevice, [input, device, kind, copy]) => {
                return self.convert(input, kind, Some(parse(device)?), flag(copy)?)
            }
            (Kernel::Transpose, [input, first, second]) => {
                self.tensor(input)?.transpose(parse(first)?, parse(second)?)
            }
            (Kernel::TransposeInPlace, [input, first, second]) => {
                return self.output(input, |out| {
                    out.transpose_(parse(first)?, parse(second)?)
                        .map_err(message)
                });
            }
            (Kernel::Unsqueeze, [input, dim]) => self.tensor(input)?.unsqueeze(parse(dim)?),
            (Kernel::View, [input, dims]) => self.tensor(input)?.view(&list(dims)?),
            (Kernel::Zero, [input]) => {
                self.tensor(input)?.zero_().map_err(message)?;
                return Ok(DispatchOutput::Existing(input));
            }
            (Kernel::Unary(apply), [input]) => apply(self.tensor(input)?),
            (Kernel::Binary(apply), [left, right]) => {
                apply(self.tensor(left)?, self.tensor(right)?)
            }
            (Kernel::Scalar(apply), [left, right]) => apply(self.tensor(left)?, scalar(right)?),
            (Kernel::Reduce(apply), [input, dims, keepdim, kind @ ..]) => apply(
                self.tensor(input)?,
                Some(&list(dims)?),
                flag(keepdim)?,
                optional_dtype(kind)?,
            ),
            (Kernel::AxisReduce(apply), [input, dims, keepdim]) => {
                apply(self.tensor(input)?, &list(dims)?, flag(keepdim)?)
            }
            (Kernel::TruthReduce(apply), [input, dims, keepdim]) => {
                apply(self.tensor(input)?, Some(&list(dims)?), flag(keepdim)?)
            }
            (Kernel::Batch2(kernel), args) => return batch2::evaluate(self, kernel, args),
            _ => return Err("invalid operator arguments".into()),
        };
        result.map(DispatchOutput::New).map_err(message)
    }

    fn convert<'a>(
        &self,
        id: &'a str,
        kind: &str,
        device: Option<Device>,
        copy: bool,
    ) -> Result<DispatchOutput<'a>, String> {
        let input = self.tensor(id)?;
        let kind = optional(kind, dtype)?.unwrap_or_else(|| input.dtype());
        let device = device.unwrap_or_else(|| input.device());
        if input.dtype() == kind && input.device() == device {
            return Ok(if copy {
                DispatchOutput::New(input.clone_tensor())
            } else {
                DispatchOutput::Existing(id)
            });
        }
        input
            .to_device_dtype(device, kind)
            .map(DispatchOutput::New)
            .map_err(message)
    }

    fn output<'a>(
        &self,
        id: &'a str,
        write: impl FnOnce(&mut TypedTensor) -> Result<(), String>,
    ) -> Result<DispatchOutput<'a>, String> {
        let mut target = self.tensor(id)?.clone();
        write(&mut target)?;
        Ok(DispatchOutput::Updated(id, target))
    }

    fn run(&mut self, fields: &[&str]) -> Reply {
        match fields {
            ["new", shape, values, requires_grad, kind, device] => {
                let shape = list(shape)?;
                let kind = dtype(kind)?;
                let device = parse::<Device>(device)?;
                let tracked = flag(requires_grad)?;
                let tensor = if device == Device::Cpu {
                    let values = wire::split(values)
                        .map(scalar)
                        .collect::<Result<Vec<_>, _>>()?;
                    TypedTensor::from_scalars(values, &shape, kind, tracked)
                } else {
                    TypedTensor::empty(&shape, kind, device, tracked)
                }
                .map_err(message)?;
                self.save(tensor)
            }
            ["full", shape, value, requires_grad, kind, device] => {
                let tensor = TypedTensor::full(
                    &list(shape)?,
                    scalar(value)?,
                    dtype(kind)?,
                    parse(device)?,
                    flag(requires_grad)?,
                )
                .map_err(message)?;
                self.save(tensor)
            }
            ["release", id] => {
                self.tensors
                    .remove(&parse(id)?)
                    .ok_or("unknown tensor handle")?;
                Ok(String::new())
            }
            ["shares_storage", left, right] => {
                let shared = self.tensor(left)?.shares_storage(self.tensor(right)?);
                Ok(u8::from(shared).to_string())
            }
            ["is_view_of", view, base] => {
                let is_view = self.tensor(view)?.is_view_of(self.tensor(base)?);
                Ok(u8::from(is_view).to_string())
            }
            ["dispatch", name, record_grad, args @ ..] => {
                self.dispatch(name, flag(record_grad)?, args)
            }
            [command @ ("inspect" | "metadata"), id] => {
                let tensor = self.tensor(id)?;
                let values = if tensor.is_meta() || *command == "metadata" {
                    String::new()
                } else {
                    join(
                        tensor
                            .scalars()
                            .map_err(message)?
                            .into_iter()
                            .map(scalar_text),
                    )
                };
                Ok(format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{values}",
                    join(tensor.shape().iter()),
                    join(tensor.strides().iter()),
                    tensor.storage_offset(),
                    tensor.version(),
                    u8::from(tensor.requires_grad()),
                    u8::from(tensor.is_contiguous()),
                    u8::from(tensor.is_conj()),
                ))
            }
            ["is_leaf", id] => Ok(u8::from(self.tensor(id)?.is_leaf()).to_string()),
            ["requires_grad", id, enabled] => {
                self.tensor(id)?
                    .requires_grad_(flag(enabled)?)
                    .map_err(message)?;
                Ok(String::new())
            }
            ["backward", id, gradient, retain] => {
                let gradient = optional(gradient, |id| self.tensor(id))?;
                self.tensor(id)?
                    .backward_with_retention(gradient, flag(retain)?)
                    .map_err(message)?;
                Ok(String::new())
            }
            ["grad", id] => match self.tensor(id)?.grad() {
                Some(grad) => self.save(grad),
                None => Ok(String::new()),
            },
            ["differentiate", id, input, seed] => {
                let seed = optional(seed, |id| self.tensor(id))?;
                let gradient = self
                    .tensor(id)?
                    .gradient_with_graph(self.tensor(input)?, seed)
                    .map_err(message)?;
                self.save(gradient)
            }
            _ => Err("invalid command".into()),
        }
    }
}

fn like(
    input: &TypedTensor,
    fill: ScalarValue,
    kind: &str,
    device: &str,
    tracked: &str,
) -> Result<rutorch::Result<TypedTensor>, String> {
    let kind = optional(kind, dtype)?.unwrap_or_else(|| input.dtype());
    let device = optional(device, parse)?.unwrap_or_else(|| input.device());
    Ok(input.full_like(fill, kind, device, flag(tracked)?))
}

fn description(id: impl std::fmt::Display, tensor: &TypedTensor) -> String {
    format!("{id}\t{}\t{}", dtype_name(tensor.dtype()), tensor.device())
}

fn alpha(fields: &[&str]) -> Result<ScalarValue, String> {
    match fields {
        [] => Ok(ScalarValue::Integer(1)),
        [value] => scalar(value),
        _ => Err("invalid operator arguments".into()),
    }
}

fn optional_dtype(fields: &[&str]) -> Result<Option<rutorch::DType>, String> {
    match fields {
        [] => Ok(None),
        [value] => optional(value, dtype),
        _ => Err("invalid operator arguments".into()),
    }
}

fn main() -> io::Result<()> {
    let mut session = Session {
        tensors: HashMap::new(),
        next_id: 1,
    };
    let mut stdout = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields: Vec<_> = line.split('\t').collect();
        match session.run(&fields) {
            Ok(payload) => writeln!(stdout, "ok\t{payload}")?,
            Err(error) if error.starts_with("missing\t") => writeln!(stdout, "{error}")?,
            Err(error) => writeln!(stdout, "error\t{}", error.replace(['\t', '\n', '\r'], " "))?,
        }
        stdout.flush()?;
    }
    Ok(())
}
