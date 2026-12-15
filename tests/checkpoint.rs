use rutorch::{
    checkpoint::{self, Checkpoint, CheckpointError},
    Tensor,
};

fn checkpoint_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::from((header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

#[test]
fn reads_metadata_escaped_names_and_empty_tensors() -> Result<(), CheckpointError> {
    let bytes = checkpoint_bytes(
        r#"{"__metadata__":{"format":"pt"},"a\u03bb\uD83D\uDE00":{"shape":[],"data_offsets":[0,4],"dtype":"F32"},"empty":{"dtype":"F32","shape":[0,2],"data_offsets":[4,4]}} "#,
        &1.5f32.to_le_bytes(),
    );
    let checkpoint = Checkpoint::from_bytes(&bytes)?;
    let scalar = checkpoint.tensor("aλ😀", true)?;
    assert!(scalar.shape().is_empty());
    assert_eq!(scalar.data(), &[1.5]);
    scalar.backward()?;
    assert_eq!(scalar.grad().as_deref(), Some(&[1.0][..]));

    let empty = checkpoint.tensor("empty", false)?;
    assert_eq!(empty.shape(), &[0, 2]);
    assert!(empty.data().is_empty());
    assert!(!empty.requires_grad());
    assert!(matches!(
        checkpoint.tensor("missing", false),
        Err(CheckpointError::MissingTensor(_))
    ));
    Ok(())
}

#[test]
fn serializes_frozen_and_trainable_tensors_without_gradients() -> Result<(), CheckpointError> {
    let weight = Tensor::new(vec![-0.25, 0.5], &[1, 2], true)?;
    weight.sum().backward()?;
    let bias = Tensor::scalar(0.125, false);
    let bytes = checkpoint::to_bytes([("weight", &weight), ("bias\"\\\n", &bias)])?;
    let checkpoint = Checkpoint::from_bytes(&bytes)?;
    let reloaded = checkpoint.tensor("weight", true)?;
    assert_eq!(reloaded.shape(), &[1, 2]);
    assert_eq!(reloaded.data(), weight.data());
    assert!(reloaded.grad().is_none());
    assert_eq!(checkpoint.tensor("bias\"\\\n", false)?.data(), bias.data());

    assert!(checkpoint::to_bytes([("x", &weight), ("x", &bias)]).is_err());
    assert!(checkpoint::to_bytes([("__metadata__", &weight)]).is_err());
    Ok(())
}

#[test]
fn rejects_malformed_descriptors_and_unindexed_payloads() {
    let headers = [
        r#"{"x":{"dtype":"C128","shape":[1],"data_offsets":[0,16]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#,
        r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"__metadata__":{"format":"pt","format":"other"},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"\uD800":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}false"#,
        "{}",
    ];
    for header in headers {
        assert!(
            Checkpoint::from_bytes(&checkpoint_bytes(header, &[0; 4])).is_err(),
            "{header}"
        );
    }
    assert!(Checkpoint::from_bytes(&[0; 3]).is_err());
    assert!(Checkpoint::from_bytes(&u64::MAX.to_le_bytes()).is_err());
    assert!(Checkpoint::from_bytes(&20u64.to_le_bytes()).is_err());

    let overflow = format!(
        r#"{{"x":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,4]}}}}"#,
        usize::MAX
    );
    assert!(Checkpoint::from_bytes(&checkpoint_bytes(&overflow, &[0; 4])).is_err());
}

#[test]
fn validates_typed_payloads_and_preserves_integer_bits() -> Result<(), CheckpointError> {
    use rutorch::{checkpoint::CheckpointTensor, BoolTensor, IndexTensor};

    let large = IndexTensor::new(vec![i64::MIN, 9_007_199_254_740_993, i64::MAX], &[3])?;
    let mask = BoolTensor::new(vec![false, true], &[1, 2])?;
    let empty = IndexTensor::new(Vec::new(), &[0, 2])?;
    let bytes = checkpoint::to_bytes_typed([
        ("empty", CheckpointTensor::I64(&empty)),
        ("large", CheckpointTensor::I64(&large)),
        ("mask", CheckpointTensor::Bool(&mask)),
    ])?;
    let checkpoint = Checkpoint::from_bytes(&bytes)?;
    assert_eq!(checkpoint.index_tensor("large")?, large);
    assert_eq!(checkpoint.index_tensor("empty")?, empty);
    assert_eq!(checkpoint.bool_tensor("mask")?, mask);
    assert!(checkpoint.tensor("large", false).is_err());
    assert!(checkpoint.index_tensor("mask").is_err());

    let bad = checkpoint_bytes(
        r#"{"x":{"dtype":"BOOL","shape":[1],"data_offsets":[0,1]}}"#,
        &[2],
    );
    assert!(Checkpoint::from_bytes(&bad)?.bool_tensor("x").is_err());
    Ok(())
}
