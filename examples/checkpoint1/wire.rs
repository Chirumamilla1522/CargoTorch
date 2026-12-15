use std::fmt::Display;
use std::str::FromStr;

use rutorch::{DType, Error, ScalarValue};

macro_rules! dtypes {
    ($($dtype:ident => $name:literal),+ $(,)?) => {
        pub(super) fn dtype(value: &str) -> Result<DType, String> {
            match value.strip_prefix("torch.").unwrap_or(value) {
                $($name => Ok(DType::$dtype),)+
                _ => Err(format!("invalid dtype {value:?}")),
            }
        }

        pub(super) fn dtype_name(dtype: DType) -> &'static str {
            match dtype { $(DType::$dtype => $name,)+ }
        }
    };
}

dtypes!(
    Bool => "bool", U8 => "uint8", I8 => "int8", I16 => "int16", I32 => "int32",
    I64 => "int64", F16 => "float16", BF16 => "bfloat16", F32 => "float32",
    F64 => "float64", C32 => "complex32", C64 => "complex64", C128 => "complex128",
);

pub(super) fn parse<T: FromStr>(value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("invalid argument {value:?}"))
}

pub(super) fn optional<T>(
    value: &str,
    decode: impl FnOnce(&str) -> Result<T, String>,
) -> Result<Option<T>, String> {
    if value.is_empty() {
        Ok(None)
    } else {
        decode(value).map(Some)
    }
}

pub(super) fn scalar(value: &str) -> Result<ScalarValue, String> {
    match value {
        "True" => Ok(ScalarValue::Bool(true)),
        "False" => Ok(ScalarValue::Bool(false)),
        value => {
            if let Some((re, im)) = value.split_once(':') {
                return Ok(ScalarValue::Complex {
                    re: parse(re)?,
                    im: parse(im)?,
                });
            }
            if let Ok(integer) = value.parse::<i64>() {
                return Ok(ScalarValue::Integer(integer));
            }
            // Integer literals should never silently lose bits through an f64 conversion.
            if value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'+' | b'-'))
            {
                return Err(format!("integer scalar out of range: {value}"));
            }
            parse(value).map(ScalarValue::Float)
        }
    }
}

pub(super) fn scalar_text(value: ScalarValue) -> String {
    match value {
        ScalarValue::Bool(value) => u8::from(value).to_string(),
        ScalarValue::Integer(value) => value.to_string(),
        ScalarValue::Float(value) => value.to_string(),
        ScalarValue::Complex { re, im } => format!("{re}:{im}"),
    }
}

pub(super) fn split(value: &str) -> impl Iterator<Item = &str> {
    value.split_terminator(',')
}

pub(super) fn list<T: FromStr>(value: &str) -> Result<Vec<T>, String> {
    split(value).map(parse).collect()
}

pub(super) fn join(values: impl Iterator<Item = impl Display>) -> String {
    values
        .map(|value| value.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

pub(super) fn flag(value: &str) -> Result<bool, String> {
    match value {
        "0" | "False" => Ok(false),
        "1" | "True" => Ok(true),
        _ => Err("invalid boolean flag".into()),
    }
}

pub(super) fn message(error: Error) -> String {
    error.to_string()
}
