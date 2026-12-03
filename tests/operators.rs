use std::{error::Error, fs};

use rutorch::{
    checkpoint::{self, Checkpoint, CheckpointTensor},
    nn::{Conv2dOptions, MaxPool2dOptions},
    Result, Tensor,
};

#[test]
fn broadcast_matmul_keeps_rank_and_accumulates_reused_batches() -> Result<()> {
    let vector = Tensor::new(vec![1.0, 2.0], &[2], true)?;
    let right = Tensor::new(vec![3.0, 4.0, 5.0, 6.0], &[2, 2, 1], true)?;
    let result = vector.matmul(&right)?;
    assert_eq!(result.shape(), &[2, 1]);
    assert_eq!(result.data(), &[11.0, 17.0]);
    result.sum().backward()?;
    assert_eq!(vector.grad().unwrap(), vec![8.0, 10.0]);
    assert_eq!(right.grad().unwrap(), vec![1.0, 2.0, 1.0, 2.0]);
    assert!(vector.matmul(&Tensor::scalar(1.0, false)).is_err());
    Ok(())
}

#[test]
fn pool_overlapping_windows_add_gradients_at_the_maximum() -> Result<()> {
    let input = Tensor::new(vec![0.0, 0.0, 0.0, 9.0, 0.0, 0.0], &[1, 2, 3], true)?;
    let options = MaxPool2dOptions {
        stride: Some([1, 1]),
        ..MaxPool2dOptions::new([2, 2])
    };
    let output = input.max_pool2d(options)?;
    assert_eq!(output.shape(), &[1, 1, 2]);
    assert_eq!(output.data(), &[9.0, 0.0]);
    output.backward_with(&[2.0, 3.0])?;
    assert_eq!(input.grad().unwrap(), vec![0.0, 3.0, 0.0, 2.0, 0.0, 0.0]);

    input.zero_grad();
    let middle = Tensor::new(vec![0.0, 0.0, 0.0, 0.0, 9.0, 0.0], &[1, 2, 3], true)?;
    middle.max_pool2d(options)?.sum().backward()?;
    assert_eq!(middle.grad().unwrap(), vec![0.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
    Ok(())
}

#[test]
fn axis_and_spatial_errors_are_handled() -> Result<()> {
    let input = Tensor::new(vec![1.0; 6], &[1, 2, 3], false)?;
    assert!(input.permute(&[0, 0, 2]).is_err());
    assert!(input.sum_dim(-4, false).is_err());
    assert!(input.max_pool2d(MaxPool2dOptions::new([3, 1])).is_err());
    let weight = Tensor::new(vec![1.0; 4], &[1, 1, 2, 2], false)?;
    let options = Conv2dOptions {
        groups: 2,
        ..Default::default()
    };
    assert!(input.conv2d(&weight, None, options).is_err());
    Ok(())
}

#[test]
#[ignore = "requires fixtures from tests/operator_fixtures.py"]
fn pytorch_forward_and_backward() -> std::result::Result<(), Box<dyn Error>> {
    let path = std::env::var_os("RUTORCH_OPERATOR_FIXTURES")
        .ok_or("run tests/operator_fixtures.py to supply PyTorch values")?;
    let bytes = fs::read(path)?;
    let checkpoint = Checkpoint::from_bytes(&bytes)?;
    for name in [
        "dot",
        "matrix_vector",
        "vector_batched",
        "broadcast_matmul",
        "empty_batch_matmul",
        "zero_inner_matmul",
        "div",
    ] {
        let case = Case::new(&checkpoint, name);
        let input = case.tensor("input", true)?;
        let other = case.tensor("other", true)?;
        let output = if name == "div" {
            input.div(&other)?
        } else {
            input.matmul(&other)?
        };
        case.check(&output, &[("input", &input), ("other", &other)])?;
    }

    check_conv(
        Case::new(&checkpoint, "grouped_conv"),
        Conv2dOptions {
            stride: [2, 1],
            padding: [1, 2],
            dilation: [2, 2],
            groups: 2,
        },
        true,
    )?;
    check_conv(
        Case::new(&checkpoint, "conv_chw"),
        Default::default(),
        false,
    )?;
    check_conv(
        Case::new(&checkpoint, "empty_conv"),
        Default::default(),
        true,
    )?;

    check_unary(&checkpoint, "pool_ceil", |input| {
        input.max_pool2d(MaxPool2dOptions {
            stride: Some([2, 2]),
            padding: [1, 1],
            dilation: [2, 1],
            ceil_mode: true,
            ..MaxPool2dOptions::new([2, 3])
        })
    })?;
    check_unary(&checkpoint, "pool_ties", |input| {
        input.max_pool2d(MaxPool2dOptions {
            stride: Some([1, 1]),
            ..MaxPool2dOptions::new([2, 2])
        })
    })?;
    check_unary(&checkpoint, "permute", |input| input.permute(&[2, -3, 1]))?;
    check_unary(&checkpoint, "transpose", |input| input.transpose(-3, -1))?;
    check_unary(&checkpoint, "sum_dim", |input| input.sum_dim(-2, true))?;
    check_unary(&checkpoint, "mean_dim", |input| input.mean_dim(1, false))?;
    check_unary(&checkpoint, "empty_mean", |input| input.mean_dim(1, false))?;
    check_unary(&checkpoint, "softmax", |input| input.softmax(1))?;
    check_unary(&checkpoint, "log_softmax", |input| input.log_softmax(-1))?;
    check_unary(&checkpoint, "exp", |input| Ok(input.exp()))?;
    check_unary(&checkpoint, "log", |input| Ok(input.log()))?;
    check_unary(&checkpoint, "sigmoid", |input| Ok(input.sigmoid()))?;
    check_unary(&checkpoint, "tanh", |input| Ok(input.tanh()))?;
    check_unary(&checkpoint, "gelu_tanh", |input| Ok(input.gelu_tanh()))?;
    check_unary(&checkpoint, "embedding", |input| {
        input.embedding(&[0, 2, 2, 3, 1, 0], &[2, 3], Some(0))
    })?;
    check_unary(&checkpoint, "norm_no_affine", |input| {
        input.layer_norm(&[4], None, None, 1e-5)
    })?;
    let case = Case::new(&checkpoint, "layer_norm");
    let input = case.tensor("input", true)?;
    let weight = case.tensor("weight", true)?;
    let bias = case.tensor("bias", true)?;
    case.check(
        &input.layer_norm(&[3, 4], Some(&weight), Some(&bias), 1e-4)?,
        &[("input", &input), ("weight", &weight), ("bias", &bias)],
    )?;
    for (name, axis) in [("gather", -2), ("empty_gather", 0)] {
        let index = checkpoint.index_tensor(&format!("{name}.index"))?;
        check_unary(&checkpoint, name, |input| input.gather(axis, &index))?;
    }

    let mask = checkpoint.bool_tensor("masked_fill.mask")?;
    check_unary(&checkpoint, "masked_fill", |input| {
        input.masked_fill(&mask, f32::NEG_INFINITY)
    })?;
    let indices = checkpoint.index_tensor("typed_embedding.index")?;
    check_unary(&checkpoint, "typed_embedding", |input| {
        input.embedding_indices(&indices, Some(-1))
    })?;

    check_unary(&checkpoint, "strided_view", |input| {
        input
            .slice(0, Some(1), None, 1)?
            .slice(1, Some(-6), None, 2)?
            .select(0, -1)?
            .view(&[1, -1])
    })?;
    check_unary(&checkpoint, "expanded_view", |input| {
        input.expand(&[2, -1, 4])?.permute(&[1, 0, 2])
    })?;
    check_unary(&checkpoint, "reshape_strided", |input| {
        input
            .slice(1, Some(1), None, 1)?
            .transpose(0, 1)?
            .reshape_inferred(&[-1])
    })?;
    check_unary(&checkpoint, "contiguous_strided", |input| {
        Ok(input.transpose2d()?.contiguous())
    })?;
    check_unary(&checkpoint, "strided_relu_exp", |input| {
        Ok(input
            .slice(1, Some(1), None, 2)?
            .transpose2d()?
            .relu()
            .exp())
    })?;
    check_unary(&checkpoint, "overlapping_as_strided", |input| {
        input.expand(&[3, 4])?.as_strided(&[2, 3], &[1, 1], None)
    })?;
    check_unary(&checkpoint, "as_strided_outside_parent", |input| {
        input.narrow(0, 2, 2)?.as_strided(&[4], &[1], Some(0))
    })?;
    check_unary(&checkpoint, "strided_unfold", |input| {
        input.transpose2d()?.unfold(-1, 3, 1)
    })?;
    check_unary(&checkpoint, "strided_diagonal", |input| {
        input.diagonal(-1, 1, -1)
    })?;
    check_unary(&checkpoint, "strided_narrow", |input| {
        input.transpose2d()?.narrow(0, -3, 2)
    })?;
    check_unary(&checkpoint, "squeeze_unsqueeze", |input| {
        Ok(input
            .transpose2d()?
            .unsqueeze(-2)?
            .squeeze_dim(1)?
            .squeeze())
    })?;
    check_unary(&checkpoint, "flatten_strided", |input| {
        input.transpose(0, 2)?.flatten(1, -1)
    })?;
    let case = Case::new(&checkpoint, "view_chain_matmul");
    let input = case.tensor("input", true)?;
    let other = case.tensor("other", true)?;
    case.check(
        &input
            .slice(1, Some(1), None, 2)?
            .transpose2d()?
            .matmul(&other.transpose2d()?)?,
        &[("input", &input), ("other", &other)],
    )?;

    let path =
        std::env::var_os("RUTORCH_TYPED_ROUNDTRIP").ok_or("missing roundtrip output path")?;
    let indices = checkpoint.index_tensor("gather.index")?;
    let values = checkpoint.tensor("gather.input", false)?;
    fs::write(
        path,
        checkpoint::to_bytes_typed([
            ("indices", CheckpointTensor::I64(&indices)),
            ("mask", CheckpointTensor::Bool(&mask)),
            ("values", CheckpointTensor::F32(&values)),
        ])?,
    )?;
    Ok(())
}

struct Case<'a> {
    checkpoint: &'a Checkpoint<'a>,
    name: &'a str,
}

type TestResult<T = ()> = std::result::Result<T, Box<dyn Error>>;

impl<'a> Case<'a> {
    fn new(checkpoint: &'a Checkpoint<'a>, name: &'a str) -> Self {
        Self { checkpoint, name }
    }

    fn tensor(&self, name: &str, tracked: bool) -> TestResult<Tensor> {
        Ok(self
            .checkpoint
            .tensor(&format!("{}.{name}", self.name), tracked)?)
    }

    fn check(&self, output: &Tensor, inputs: &[(&str, &Tensor)]) -> TestResult {
        let expected = self.tensor("output", false)?;
        assert_eq!(output.shape(), expected.shape(), "{}.output", self.name);
        self.check_data(output.data(), expected.data(), "output");
        let strides_key = format!("{}.strides", self.name);
        if self.checkpoint.contains(&strides_key) {
            let strides = self.checkpoint.index_tensor(&strides_key)?;
            let actual: Vec<_> = output
                .strides()
                .iter()
                .map(|&stride| stride as i64)
                .collect();
            assert_eq!(actual, strides.data(), "{}.strides", self.name);
            let offset = self
                .checkpoint
                .index_tensor(&format!("{}.offset", self.name))?;
            assert_eq!(
                &[output.storage_offset() as i64],
                offset.data(),
                "{}.offset",
                self.name
            );
        }
        output.backward_with(self.tensor("upstream", false)?.data())?;
        for &(name, tensor) in inputs {
            let expected = self.tensor(&format!("{name}_grad"), false)?;
            assert_eq!(
                tensor.shape(),
                expected.shape(),
                "{}.{name}_grad",
                self.name
            );
            let actual = tensor.grad().expect("input gradient");
            self.check_data(&actual, expected.data(), &format!("{name}_grad"));
        }
        Ok(())
    }

    fn check_data(&self, actual: &[f32], expected: &[f32], name: &str) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let close = actual == expected
                || (actual.is_nan() && expected.is_nan())
                || (actual.is_finite()
                    && expected.is_finite()
                    && (actual - expected).abs() <= 2e-5 + 2e-4 * expected.abs());
            assert!(
                close,
                "{}.{name}[{index}]: {actual} != {expected}",
                self.name
            );
        }
    }
}

#[test]
fn views_share_storage_and_reshape_copies_only_when_required() -> Result<()> {
    let input = Tensor::new((0..12).map(|i| i as f32).collect(), &[3, 4], true)?;
    let row = input.select(0, -1)?;
    assert!(row.shares_storage(&input));
    assert!(row.is_contiguous());
    assert_eq!(row.storage_offset(), 8);
    assert_eq!(row.data(), &[8., 9., 10., 11.]);
    assert!(row.contiguous().shares_storage(&input));

    let transpose = input.transpose2d()?;
    assert!(transpose.shares_storage(&input));
    assert!(!transpose.is_contiguous());
    assert_eq!(transpose.strides(), &[1, 4]);
    assert!(transpose.view(&[-1]).is_err());
    assert!(transpose.detach().shares_storage(&input));
    assert!(transpose.view(&[4, 1, 3])?.shares_storage(&input));
    let flattened = transpose.reshape_inferred(&[-1])?;
    assert!(!flattened.shares_storage(&input));
    assert!(!flattened.shares_storage(&transpose.contiguous()));
    assert_eq!(
        flattened.data(),
        &[0., 4., 8., 1., 5., 9., 2., 6., 10., 3., 7., 11.]
    );

    let values = input.slice(1, None, None, 2)?.view(&[-1])?;
    assert!(values.shares_storage(&input));
    assert_eq!(values.strides(), &[2]);
    assert_eq!(values.data(), &[0., 2., 4., 6., 8., 10.]);
    let empty = input.slice(0, Some(3), None, 1)?;
    assert!(empty.shares_storage(&input));
    assert!(empty.is_contiguous());
    assert_eq!(empty.storage_offset(), 12);
    assert!(empty.data().is_empty());
    assert_eq!(empty.view(&[-1, 4])?.shape(), &[0, 4]);
    assert!(empty.view(&[0, -1]).is_err());
    assert!(input.view(&[-1, -1]).is_err());
    assert!(input.expand(&[-1, 3, 4]).is_err());
    assert!(input.select(0, -4).is_err());
    assert!(input.slice(0, None, None, 0).is_err());
    assert!(input.as_strided(&[2, 4], &[usize::MAX, 1], None).is_err());
    assert!(input.as_strided(&[2, 4], &[4, 1], Some(5)).is_err());
    let windows = input.as_strided(&[2, 3], &[1, 1], Some(2))?;
    assert!(windows.shares_storage(&input));
    windows.sum().backward()?;
    assert_eq!(
        input.grad().unwrap(),
        vec![0., 0., 1., 2., 2., 1., 0., 0., 0., 0., 0., 0.]
    );
    Ok(())
}

fn check_unary(
    checkpoint: &Checkpoint<'_>,
    name: &str,
    operator: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> TestResult {
    let case = Case::new(checkpoint, name);
    let input = case.tensor("input", true)?;
    case.check(&operator(&input)?, &[("input", &input)])
}

fn check_conv(case: Case<'_>, options: Conv2dOptions, has_bias: bool) -> TestResult {
    let input = case.tensor("input", true)?;
    let weight = case.tensor("weight", true)?;
    let bias = has_bias.then(|| case.tensor("bias", true)).transpose()?;
    let mut inputs = vec![("input", &input), ("weight", &weight)];
    if let Some(bias) = &bias {
        inputs.push(("bias", bias));
    }
    case.check(&input.conv2d(&weight, bias.as_ref(), options)?, &inputs)
}

#[test]
fn typed_indices_validate_bounds_and_accumulate_scalar_gradients() -> Result<()> {
    use rutorch::{BoolTensor, IndexTensor};

    let input = Tensor::scalar(2.0, true);
    let repeated = IndexTensor::new(vec![0, 0], &[2])?;
    input.gather(0, &repeated)?.backward_with(&[3.0, -1.0])?;
    assert_eq!(input.grad().unwrap(), vec![2.0]);
    assert!(input.gather(1, &repeated).is_err());
    let negative = IndexTensor::new(vec![-1], &[1])?;
    assert!(input.gather(0, &negative).is_err());
    let mask = BoolTensor::new(vec![true, false], &[2])?;
    input.zero_grad();
    let filled = input.masked_fill(&mask, 7.0)?;
    assert_eq!(filled.data(), &[7.0, 2.0]);
    filled.backward_with(&[f32::NAN, 4.0])?;
    assert_eq!(input.grad().unwrap(), vec![4.0]);
    Ok(())
}
