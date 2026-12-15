//! Single-process tensor owner for the Checkpoint 1 Python parity driver.

mod registry;

use std::collections::HashMap;
use std::fmt::Display;
use std::io::{self, BufRead, Write};
use std::str::FromStr;

use rutorch::{no_grad, Error, Tensor};

enum Kernel {
    Add,
    Copy,
    Matmul,
    Sum,
    Transpose,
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
        if let (Kernel::Copy, [destination, source]) = (&kernel, args) {
            let target = self.tensor(destination)?;
            let source = self.tensor(source)?;
            let copy = || target.copy_(source);
            if record_grad { copy() } else { no_grad(copy) }.map_err(message)?;
            return Ok(destination.to_string());
        }
        let evaluate = || -> Result<Tensor, String> {
            let result = match (kernel, args) {
                (Kernel::Add, [left, right] | [left, right, _]) => {
                    let alpha: f32 = args
                        .get(2)
                        .map(|value| parse(value))
                        .transpose()?
                        .unwrap_or(1.0);
                    let right = self.tensor(right)?;
                    let scaled;
                    let right = if alpha == 1.0 {
                        right
                    } else {
                        scaled = right.mul(&Tensor::scalar(alpha, false)).map_err(message)?;
                        &scaled
                    };
                    self.tensor(left)?.add(right)
                }
                (Kernel::Matmul, [left, right]) => self.tensor(left)?.matmul(self.tensor(right)?),
                (Kernel::Sum, [input]) => Ok(self.tensor(input)?.sum()),
                (Kernel::Transpose, [input, first, second]) => {
                    self.tensor(input)?.transpose(parse(first)?, parse(second)?)
                }
                _ => return Err("invalid operator arguments".into()),
            };
            result.map_err(message)
        };

        let result = if record_grad {
            evaluate()
        } else {
            no_grad(evaluate)
        }?;
        self.save(result)
    }

    fn run(&mut self, fields: &[&str]) -> Reply {
        match fields {
            ["new", shape, values, requires_grad] => {
                let tensor = Tensor::new(list(values)?, &list(shape)?, flag(requires_grad)?)
                    .map_err(message)?;
                self.save(tensor)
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
