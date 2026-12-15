//! Load and serialize named CPU tensors in the SafeTensors format.

mod header;

use std::collections::{BTreeMap, HashSet};
use std::fmt::{self, Write};
use std::ops::Range;

use crate::{
    numel, BFloat16, BoolTensor, Complex32, DType, Error, Float16, IndexTensor, Tensor, TypedTensor,
};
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
    dtype: DType,
    shape: Vec<usize>,
    bytes: Range<usize>,
}

impl DType {
    fn from_safetensors_name(name: &str) -> Option<Self> {
        match name {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "I16" => Some(Self::I16),
            "I32" => Some(Self::I32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::BF16),
            "F32" => Some(Self::F32),
            "F64" => Some(Self::F64),
            "I64" => Some(Self::I64),
            "C64" => Some(Self::C64),
            _ => None,
        }
    }

    fn safetensors_name(self) -> Option<&'static str> {
        Some(match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F32 => "F32",
            Self::F64 => "F64",
            Self::C64 => "C64",
            Self::C32 | Self::C128 => return None,
        })
    }
}

/// A borrowed tensor for writing a checkpoint that contains multiple dtypes.
pub enum CheckpointTensor<'a> {
    F32(&'a Tensor),
    I64(&'a IndexTensor),
    Bool(&'a BoolTensor),
    Typed(&'a TypedTensor),
}

impl CheckpointTensor<'_> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::F32(tensor) => tensor.shape(),
            Self::I64(tensor) => tensor.shape(),
            Self::Bool(tensor) => tensor.shape(),
            Self::Typed(tensor) => tensor.shape(),
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::Typed(tensor) => tensor.dtype(),
        }
    }

    fn encode(&self, bytes: &mut Vec<u8>) {
        match self {
            Self::F32(tensor) => bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes())),
            Self::I64(tensor) => bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes())),
            Self::Bool(tensor) => bytes.extend(tensor.data().iter().map(|&v| u8::from(v))),
            Self::Typed(tensor) => {
                macro_rules! encode {
                    ($values:expr) => {
                        bytes.extend($values.data().iter().flat_map(|value| value.to_le_bytes()))
                    };
                }
                match tensor {
                    TypedTensor::Bool(values) => {
                        bytes.extend(values.data().iter().map(|&v| u8::from(v)))
                    }
                    TypedTensor::U8(values) => bytes.extend_from_slice(&values.data()),
                    TypedTensor::I8(values) => encode!(values),
                    TypedTensor::I16(values) => encode!(values),
                    TypedTensor::I32(values) => encode!(values),
                    TypedTensor::I64(values) => encode!(values),
                    TypedTensor::F16(values) => encode!(values),
                    TypedTensor::BF16(values) => encode!(values),
                    TypedTensor::F32(values) => encode!(values),
                    TypedTensor::F64(values) => encode!(values),
                    TypedTensor::C64(values) => {
                        bytes.extend(values.data().iter().flat_map(|value| {
                            value
                                .re
                                .to_le_bytes()
                                .into_iter()
                                .chain(value.im.to_le_bytes())
                        }))
                    }
                    TypedTensor::C32(_) | TypedTensor::C128(_) | TypedTensor::Meta(_) => {
                        unreachable!("validated checkpoint tensor")
                    }
                }
            }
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

    pub fn dtype(&self, name: &str) -> Result<DType, CheckpointError> {
        Ok(self.entry(name)?.dtype)
    }

    /// Decodes a tensor with its checkpoint dtype and shape.
    pub fn typed_tensor(
        &self,
        name: &str,
        requires_grad: bool,
    ) -> Result<TypedTensor, CheckpointError> {
        let entry = self.entry(name)?;
        let shape = &entry.shape;
        let data = &self.data[entry.bytes.clone()];
        macro_rules! decode {
            ($type:ty) => {{
                let values: Vec<$type> = data
                    .chunks_exact(std::mem::size_of::<$type>())
                    .map(|bytes| {
                        <$type>::from_le_bytes(bytes.try_into().expect("validated dtype width"))
                    })
                    .collect();
                TypedTensor::new(values, shape, requires_grad)?
            }};
        }
        Ok(match entry.dtype {
            DType::Bool => TypedTensor::new(decode_bool(name, data)?, shape, requires_grad)?,
            DType::U8 => TypedTensor::new(data.to_vec(), shape, requires_grad)?,
            DType::I8 => decode!(i8),
            DType::I16 => decode!(i16),
            DType::I32 => decode!(i32),
            DType::I64 => decode!(i64),
            DType::F16 => decode!(Float16),
            DType::BF16 => decode!(BFloat16),
            DType::F32 => decode!(f32),
            DType::F64 => decode!(f64),
            DType::C64 => TypedTensor::new(
                data.chunks_exact(8)
                    .map(|bytes| {
                        Complex32::new(
                            f32::from_le_bytes(bytes[..4].try_into().expect("real component")),
                            f32::from_le_bytes(bytes[4..].try_into().expect("imaginary component")),
                        )
                    })
                    .collect(),
                shape,
                requires_grad,
            )?,
            DType::C32 | DType::C128 => unreachable!("validated checkpoint dtype"),
        })
    }

    pub fn tensor(&self, name: &str, requires_grad: bool) -> Result<Tensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, DType::F32, "expected dtype F32")?;
        let data = data
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
            .collect();
        Ok(Tensor::new(data, shape, requires_grad)?)
    }

    pub fn index_tensor(&self, name: &str) -> Result<IndexTensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, DType::I64, "expected dtype I64")?;
        let data = data
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().expect("eight-byte chunk")))
            .collect();
        Ok(IndexTensor::new(data, shape)?)
    }

    pub fn bool_tensor(&self, name: &str) -> Result<BoolTensor, CheckpointError> {
        let (shape, data) = self.typed_data(name, DType::Bool, "expected dtype BOOL")?;
        Ok(BoolTensor::new(decode_bool(name, data)?, shape)?)
    }

    fn entry(&self, name: &str) -> Result<&Entry, CheckpointError> {
        self.entries
            .get(name)
            .ok_or_else(|| CheckpointError::MissingTensor(name.into()))
    }

    fn typed_data(
        &self,
        name: &str,
        dtype: DType,
        issue: &'static str,
    ) -> Result<(&[usize], &[u8]), CheckpointError> {
        let entry = self.entry(name)?;
        if entry.dtype != dtype {
            return Err(CheckpointError::Tensor {
                name: name.into(),
                issue,
            });
        }
        Ok((&entry.shape, &self.data[entry.bytes.clone()]))
    }
}

fn decode_bool(name: &str, data: &[u8]) -> Result<Vec<bool>, CheckpointError> {
    data.iter()
        .map(|byte| match byte {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CheckpointError::Tensor {
                name: name.into(),
                issue: "invalid BOOL byte",
            }),
        })
        .collect()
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
        .and_then(DType::from_safetensors_name)
        .ok_or_else(|| issue("missing or unsupported dtype"))?;
    let shape = shape.ok_or_else(|| issue("missing shape"))?;
    let offsets = offsets.ok_or_else(|| issue("missing data offsets"))?;
    let [start, end] = offsets[..] else {
        return Err(issue("expected two data offsets"));
    };
    let size = numel(&shape)?
        .checked_mul(dtype.item_size())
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

/// Serializes named tensors of supported CPU dtypes in a single checkpoint.
pub fn to_bytes_typed<'a>(
    tensors: impl IntoIterator<Item = (&'a str, CheckpointTensor<'a>)>,
) -> Result<Vec<u8>, CheckpointError> {
    let mut entries = BTreeMap::new();
    for (name, tensor) in tensors {
        if matches!(&tensor, CheckpointTensor::Typed(input) if input.is_meta()) {
            return Err(Error::NoData.into());
        }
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
        let dtype_name = dtype
            .safetensors_name()
            .ok_or_else(|| CheckpointError::Tensor {
                name: name.into(),
                issue: "dtype is unsupported by SafeTensors",
            })?;
        let size = numel(tensor.shape())?
            .checked_mul(dtype.item_size())
            .ok_or(Error::ShapeOverflow)?;
        let end = offset.checked_add(size).ok_or(Error::ShapeOverflow)?;
        write!(
            header,
            ":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{offset},{end}]}}",
            dtype_name,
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
