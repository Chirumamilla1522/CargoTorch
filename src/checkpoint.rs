//! Load and serialize named F32, I64, and BOOL tensors in the SafeTensors format.

mod header;

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write};
use std::ops::Range;

use crate::{numel, BoolTensor, Error, IndexTensor, Tensor};
use header::{write_string, Json};

const MAX_HEADER_SIZE: usize = 100_000_000;

#[derive(Debug)]
pub enum CheckpointError {
    Format(&'static str),
    MissingTensor(String),
    Tensor { name: String, issue: &'static str },
    Shape(Error),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(message) => write!(formatter, "SafeTensors: {message}"),
            Self::MissingTensor(name) => write!(formatter, "missing tensor {name:?}"),
            Self::Tensor { name, issue } => write!(formatter, "tensor {name:?}: {issue}"),
            Self::Shape(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for CheckpointError {}

impl From<Error> for CheckpointError {
    fn from(error: Error) -> Self {
        Self::Shape(error)
    }
}

#[derive(Debug)]
struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    F32,
    I64,
    Bool,
}

impl Dtype {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "F32" => Some(Self::F32),
            "I64" => Some(Self::I64),
            "BOOL" => Some(Self::Bool),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::Bool => "BOOL",
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::I64 => 8,
            Self::Bool => 1,
        }
    }
}

/// A borrowed tensor for writing a checkpoint that contains multiple dtypes.
pub enum CheckpointTensor<'a> {
    F32(&'a Tensor),
    I64(&'a IndexTensor),
    Bool(&'a BoolTensor),
}

impl CheckpointTensor<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::F32(tensor) => tensor.shape(),
            Self::I64(tensor) => tensor.shape(),
            Self::Bool(tensor) => tensor.shape(),
        }
    }

    fn dtype(&self) -> Dtype {
        match self {
            Self::F32(_) => Dtype::F32,
            Self::I64(_) => Dtype::I64,
            Self::Bool(_) => Dtype::Bool,
        }
    }

    fn encode(&self, bytes: &mut Vec<u8>) {
        match self {
            Self::F32(tensor) => bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes())),
            Self::I64(tensor) => bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes())),
            Self::Bool(tensor) => bytes.extend(tensor.data().iter().map(|&v| u8::from(v))),
        }
    }
}

/// A checkpoint that borrows the input bytes and decodes named tensors on request.
#[derive(Debug)]
pub struct Checkpoint<'a> {
    data: &'a [u8],
    entries: BTreeMap<String, Entry>,
}

impl<'a> Checkpoint<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, CheckpointError> {
        let (length, contents) = bytes
            .split_at_checked(8)
            .ok_or(CheckpointError::Format("missing header length"))?;
        let length = u64::from_le_bytes(length.try_into().expect("eight-byte prefix"));
        let length = usize::try_from(length)
            .ok()
            .filter(|&length| length <= MAX_HEADER_SIZE)
            .ok_or(CheckpointError::Format("header exceeds size limit"))?;
        let (header, data) = contents
            .split_at_checked(length)
            .ok_or(CheckpointError::Format("truncated header"))?;
        if !header.starts_with(b"{") {
            return Err(CheckpointError::Format("header must start with '{'"));
        }
        let header = std::str::from_utf8(header)
            .map_err(|_| CheckpointError::Format("header must be UTF-8"))?;
        let mut json = Json::new(header);
        let mut entries = BTreeMap::new();
        let mut names = HashSet::new();
        json.object(|json, name| {
            if !names.insert(name.clone()) {
                return Err(CheckpointError::Tensor {
                    name,
                    issue: "duplicate name",
                });
            }
            if name == "__metadata__" {
                let mut keys = HashSet::new();
                json.object(|json, key| {
                    if !keys.insert(key) {
                        return Err(CheckpointError::Format("duplicate metadata key"));
                    }
                    json.string()?;
                    Ok(())
                })?;
            } else {
                let entry = parse_entry(json, &name)?;
                entries.insert(name, entry);
            }
            Ok(())
        })?;
        json.end()?;

        let mut ranges: Vec<_> = entries.values().map(|entry| &entry.bytes).collect();
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        let mut next = 0;
        for range in ranges {
            if range.start != next || range.end > data.len() {
                return Err(CheckpointError::Format(
                    "tensor byte ranges must cover the data exactly",
                ));
            }
            next = range.end;
        }
        if next != data.len() {
            return Err(CheckpointError::Format(
                "unindexed data after the last tensor",
            ));
        }

        Ok(Self { data, entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn tensor(&self, name: &str, requires_grad: bool) -> Result<Tensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, Dtype::F32)?;
        let data = data
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
            .collect();
        Ok(Tensor::new(data, shape, requires_grad)?)
    }

    pub fn index_tensor(&self, name: &str) -> Result<IndexTensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, Dtype::I64)?;
        let data = data
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")))
            .collect();
        Ok(IndexTensor::new(data, shape)?)
    }

    pub fn bool_tensor(&self, name: &str) -> Result<BoolTensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, Dtype::Bool)?;
        let data = data
            .iter()
            .map(|byte| match byte {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(CheckpointError::Tensor {
                    name: name.into(),
                    issue: "invalid BOOL byte",
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(BoolTensor::new(data, shape)?)
    }

    fn typed_data(&self, name: &str, dtype: Dtype) -> Result<(&[usize], &[u8]), CheckpointError> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| CheckpointError::MissingTensor(name.into()))?;
        if entry.dtype != dtype {
            return Err(CheckpointError::Tensor {
                name: name.into(),
                issue: match dtype {
                    Dtype::F32 => "expected dtype F32",
                    Dtype::I64 => "expected dtype I64",
                    Dtype::Bool => "expected dtype BOOL",
                },
            });
        }
        Ok((&entry.shape, &self.data[entry.bytes.clone()]))
    }
}

fn parse_entry(json: &mut Json<'_>, name: &str) -> Result<Entry, CheckpointError> {
    let issue = |issue| CheckpointError::Tensor {
        name: name.into(),
        issue,
    };
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    json.object(|json, field| {
        match field.as_str() {
            "dtype" if dtype.is_none() => dtype = Some(json.string()?),
            "shape" if shape.is_none() => shape = Some(json.sizes()?),
            "data_offsets" if offsets.is_none() => offsets = Some(json.sizes()?),
            _ => return Err(issue("unexpected or duplicate descriptor field")),
        }
        Ok(())
    })?;
    let dtype = dtype
        .as_deref()
        .and_then(Dtype::from_name)
        .ok_or_else(|| issue("missing or unsupported dtype"))?;
    let shape = shape.ok_or_else(|| issue("missing shape"))?;
    let offsets = offsets.ok_or_else(|| issue("missing data offsets"))?;
    let [start, end] = offsets[..] else {
        return Err(issue("expected two data offsets"));
    };
    let size = numel(&shape)?
        .checked_mul(dtype.bytes())
        .ok_or(Error::ShapeOverflow)?;
    if end.checked_sub(start) != Some(size) {
        return Err(issue("byte length does not match shape and dtype"));
    }
    Ok(Entry {
        dtype,
        shape,
        bytes: start..end,
    })
}

/// Serializes named tensors. Gradients are excluded from the checkpoint.
pub fn to_bytes<'a>(
    tensors: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
) -> Result<Vec<u8>, CheckpointError> {
    to_bytes_typed(
        tensors
            .into_iter()
            .map(|(name, tensor)| (name, CheckpointTensor::F32(tensor))),
    )
}

/// Serializes named F32, I64, and BOOL tensors in a single checkpoint.
pub fn to_bytes_typed<'a>(
    tensors: impl IntoIterator<Item = (&'a str, CheckpointTensor<'a>)>,
) -> Result<Vec<u8>, CheckpointError> {
    let mut entries = BTreeMap::new();
    for (name, tensor) in tensors {
        if name == "__metadata__" || entries.insert(name, tensor).is_some() {
            return Err(CheckpointError::Tensor {
                name: name.into(),
                issue: "reserved or duplicate name",
            });
        }
    }
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (index, (&name, tensor)) in entries.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        write_string(&mut header, name);
        let dtype = tensor.dtype();
        let size = numel(tensor.shape())?
            .checked_mul(dtype.bytes())
            .ok_or(Error::ShapeOverflow)?;
        let end = offset.checked_add(size).ok_or(Error::ShapeOverflow)?;
        write!(
            header,
            ":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{offset},{end}]}}",
            dtype.name(),
            tensor.shape()
        )
        .expect("writes to a string");
        offset = end;
    }
    header.push('}');
    let padding = (8 - header.len() % 8) % 8;
    if header.len() + padding > MAX_HEADER_SIZE {
        return Err(CheckpointError::Format("header exceeds size limit"));
    }
    for _ in 0..padding {
        header.push(' ');
    }
    let capacity = (8 + header.len())
        .checked_add(offset)
        .ok_or(Error::ShapeOverflow)?;
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    for tensor in entries.values() {
        tensor.encode(&mut bytes);
    }
    Ok(bytes)
}
