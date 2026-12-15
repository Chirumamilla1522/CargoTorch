//! Single-process tensor owner for the Python dispatcher parity driver.

mod registry;

use std::collections::HashMap;
use std::fmt::Display;
use std::io::{self, BufRead, Write};
use std::str::FromStr;

use rutorch::{no_grad, Error, Tensor};

enum Kernel {
    Add,
    AddInPlace,
    AddOut,
    Contiguous,
    Copy,
    Expand,
    Matmul,
    Slice,
    Sum,
    Transpose,
}

enum DispatchOutput<'a> {
    New(Tensor),
    Existing(&'a str),
}

struct Session {
    tensors: HashMap<usize, Tensor>,
    next_id: usize,
}

type Reply = Result<String, String>;

impl Session {
    fn tensor(&self, id: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(&parse(id)?)
            .ok_or_else(|| "unknown tensor handle".into())
    }

    fn save(&mut self, tensor: Tensor) -> Reply {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or("too many tensor handles")?;
        self.tensors.insert(id, tensor);
        Ok(id.to_string())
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
            DispatchOutput::Existing(id) => Ok(id.to_string()),
        }
    }

    fn evaluate<'a>(&self, kernel: Kernel, args: &[&'a str]) -> Result<DispatchOutput<'a>, String> {
        let result = match (kernel, args) {
            (Kernel::Add, [left, right, scale @ ..]) => {
                let scale = alpha(scale)?;
                let right = self.tensor(right)?;
                if scale == 1.0 {
                    self.tensor(left)?.add(right)
                } else {
                    let scaled = right.mul(&Tensor::scalar(scale, false)).map_err(message)?;
                    self.tensor(left)?.add(&scaled)
                }
            }
            (Kernel::AddInPlace, [destination, source, scale @ ..]) => {
                self.tensor(destination)?
                    .add_scaled_(self.tensor(source)?, alpha(scale)?)
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::AddOut, [left, right, destination, scale @ ..]) => {
                self.tensor(left)?
                    .add_scaled_out(
                        self.tensor(right)?,
                        alpha(scale)?,
                        self.tensor(destination)?,
                    )
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::Contiguous, [input]) => {
                let tensor = self.tensor(input)?;
                if tensor.is_contiguous() {
                    return Ok(DispatchOutput::Existing(input));
                }
                Ok(tensor.contiguous())
            }
            (Kernel::Copy, [destination, source]) => {
                self.tensor(destination)?
                    .copy_(self.tensor(source)?)
                    .map_err(message)?;
                return Ok(DispatchOutput::Existing(destination));
            }
            (Kernel::Expand, [input, shape]) => self.tensor(input)?.expand(&list(shape)?),
            (Kernel::Matmul, [left, right]) => self.tensor(left)?.matmul(self.tensor(right)?),
            (Kernel::Slice, [input, dim, start, end, step]) => self.tensor(input)?.slice(
                parse(dim)?,
                optional_bound(start)?,
                optional_bound(end)?,
                parse(step)?,
            ),
            (Kernel::Sum, [input]) => Ok(self.tensor(input)?.sum()),
            (Kernel::Transpose, [input, first, second]) => {
                self.tensor(input)?.transpose(parse(first)?, parse(second)?)
            }
            _ => return Err("invalid operator arguments".into()),
        };
        result.map(DispatchOutput::New).map_err(message)
    }

    fn run(&mut self, fields: &[&str]) -> Reply {
        match fields {
            ["new", shape, values, requires_grad] => {
                let tensor = Tensor::new(list(values)?, &list(shape)?, flag(requires_grad)?)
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
            ["dispatch", name, record_grad, args @ ..] => {
                self.dispatch(name, flag(record_grad)?, args)
            }
            ["inspect", id] => {
                let tensor = self.tensor(id)?;
                Ok(format!(
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    join(tensor.shape().iter()),
                    join(tensor.strides().iter()),
                    tensor.storage_offset(),
                    tensor.version(),
                    u8::from(tensor.requires_grad()),
                    u8::from(tensor.is_contiguous()),
                    join(tensor.data().iter())
                ))
            }
            ["backward", id] => {
                self.tensor(id)?.backward().map_err(message)?;
                Ok(String::new())
            }
            ["backward", id, gradient] => {
                let tensor = self.tensor(id)?;
                let gradient = self.tensor(gradient)?;
                if gradient.shape() != tensor.shape() {
                    return Err("gradient shape must match the output shape".into());
                }
                tensor.backward_with(&gradient.data()).map_err(message)?;
                Ok(String::new())
            }
            ["grad", id] => {
                let tensor = self.tensor(id)?;
                match tensor.grad() {
                    Some(values) => {
                        let grad = Tensor::new(values, tensor.shape(), false).map_err(message)?;
                        self.save(grad)
                    }
                    None => Ok(String::new()),
                }
            }
            _ => Err("invalid command".into()),
        }
    }
}

fn alpha(fields: &[&str]) -> Result<f32, String> {
    match fields {
        [] => Ok(1.0),
        [value] => parse(value),
        _ => Err("invalid operator arguments".into()),
    }
}

fn optional_bound(value: &str) -> Result<Option<isize>, String> {
    if value.is_empty() {
        Ok(None)
    } else {
        parse(value).map(Some)
    }
}

fn parse<T: FromStr>(value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid argument {value:?}"))
}

fn list<T: FromStr>(value: &str) -> Result<Vec<T>, String> {
    if value.is_empty() {
        Ok(Vec::new())
    } else {
        value.split(',').map(parse).collect()
    }
}

fn join(values: impl Iterator<Item = impl Display>) -> String {
    values
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn flag(value: &str) -> Result<bool, String> {
    match value {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("invalid gradient flag".into()),
    }
}

fn message(error: Error) -> String {
    error.to_string()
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
