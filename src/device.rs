use std::fmt;
use std::str::FromStr;

use crate::{Error, Result};

/// The device on which a runtime tensor is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    Meta,
    Cuda(Option<usize>),
    Mps,
}

impl fmt::Display for Device {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => formatter.write_str("cpu"),
            Self::Meta => formatter.write_str("meta"),
            Self::Cuda(None) => formatter.write_str("cuda"),
            Self::Cuda(Some(index)) => write!(formatter, "cuda:{index}"),
            Self::Mps => formatter.write_str("mps"),
        }
    }
}

impl FromStr for Device {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        match name {
            "cpu" | "cpu:0" => Ok(Self::Cpu),
            "meta" | "meta:0" => Ok(Self::Meta),
            "mps" | "mps:0" => Ok(Self::Mps),
            "cuda" => Ok(Self::Cuda(None)),
            _ => {
                let digits = name.strip_prefix("cuda:").filter(|index| {
                    !index.is_empty()
                        && (*index == "0" || !index.starts_with('0'))
                        && index.bytes().all(|byte| byte.is_ascii_digit())
                });
                digits
                    .and_then(|index| index.parse().ok())
                    .map(|index| Self::Cuda(Some(index)))
                    .ok_or(Error::InvalidArgument("invalid device"))
            }
        }
    }
}
