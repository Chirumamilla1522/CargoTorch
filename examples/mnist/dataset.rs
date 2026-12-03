use std::fs;
use std::io::{self, ErrorKind};

use rutorch::Tensor;

use crate::{CommandResult, CLASSES, FEATURES};

pub struct Images {
    pixels: Vec<u8>,
}

impl Images {
    pub fn read(path: &str) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let [magic, count, rows, columns] = idx_header(&bytes)?;
        let length = usize::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(FEATURES))
            .and_then(|size| size.checked_add(16));
        if (magic, rows, columns) != (2051, 28, 28) || length != Some(bytes.len()) {
            return Err(invalid_data(
                "expected 28x28 image data with a valid IDX image header",
            ));
        }
        let mut pixels = bytes;
        pixels.drain(..16);
        Ok(Self { pixels })
    }

    pub fn len(&self) -> usize {
        self.pixels.len() / FEATURES
    }

    pub fn batch(&self, start: usize, end: usize) -> CommandResult<Tensor> {
        let pixels = self.pixels[start * FEATURES..end * FEATURES]
            .iter()
            .map(|&pixel| f32::from(pixel) / 255.0)
            .collect();
        Ok(Tensor::new(pixels, &[end - start, FEATURES], false)?)
    }
}

pub fn labels(path: &str, expected: usize) -> io::Result<Vec<usize>> {
    let bytes = fs::read(path)?;
    let [magic, count] = idx_header(&bytes)?;
    let values = &bytes[8..];
    if magic != 2049 || usize::try_from(count).ok() != Some(expected) || values.len() != expected {
        return Err(invalid_data("IDX label count must match the image count"));
    }
    if values.iter().any(|&label| usize::from(label) >= CLASSES) {
        return Err(invalid_data("MNIST labels must be digits from 0 to 9"));
    }
    Ok(values.iter().copied().map(usize::from).collect())
}

fn idx_header<const N: usize>(bytes: &[u8]) -> io::Result<[u32; N]> {
    let header = bytes
        .get(..4 * N)
        .ok_or_else(|| invalid_data("truncated IDX header"))?;
    let mut numbers = [0; N];
    for (number, chunk) in numbers.iter_mut().zip(header.chunks_exact(4)) {
        *number = u32::from_be_bytes(chunk.try_into().expect("four-byte field"));
    }
    Ok(numbers)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}
