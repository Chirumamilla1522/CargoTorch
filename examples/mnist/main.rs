mod dataset;
mod model;

use std::env;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use rutorch::{checkpoint, optim::Sgd, Tensor};

use dataset::Images;
use model::Classifier;

const FEATURES: usize = 28 * 28;
const CLASSES: usize = 10;
const BATCH_SIZE: usize = 128;
const LEARNING_RATE: f32 = 0.15;

const USAGE: &str = "Usage:
  mnist predict WEIGHTS IMAGES [LIMIT]
  mnist evaluate WEIGHTS IMAGES LABELS [BATCH_SIZE] [LOGITS_OUT]
  mnist train INITIAL IMAGES LABELS OUTPUT EPOCHS [BATCH_SIZE] [LIMIT] [TRACE_OUT]

WEIGHTS and INITIAL are F32 SafeTensors checkpoints. IMAGES and LABELS are
uncompressed MNIST IDX files. LOGITS_OUT stores row-major little-endian F32
values. The optional training trace contains the first batch logits, loss,
and parameter gradients in SafeTensors format.";

type CommandResult<T = ()> = Result<T, Box<dyn Error>>;

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.is_empty() || args == ["--help"] || args == ["-h"] {
        println!("{USAGE}");
        return;
    }
    if let Err(error) = run(&args) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> CommandResult {
    let [mode, weights, images, options @ ..] = args else {
        return Err(USAGE.into());
    };
    match (mode.as_str(), options) {
        ("predict", options) if options.len() <= 1 => {
            let images = Images::read(images)?;
            let limit = positive(options.first(), "limit", images.len())?.min(images.len());
            predict(&Classifier::load(weights, false)?, &images, limit)
        }
        ("evaluate", [labels, options @ ..]) if options.len() <= 2 => {
            let images = Images::read(images)?;
            let labels = dataset::labels(labels, images.len())?;
            let batch_size = positive(options.first(), "batch size", BATCH_SIZE)?;
            evaluate(
                &Classifier::load(weights, false)?,
                &images,
                &labels,
                batch_size,
                options.get(1),
            )
        }
        ("train", [labels, output, epochs, options @ ..]) if options.len() <= 3 => {
            let images = Images::read(images)?;
            let mut labels = dataset::labels(labels, images.len())?;
            let epochs = positive(Some(epochs), "epochs", 1)?;
            let batch_size = positive(options.first(), "batch size", BATCH_SIZE)?;
            let limit = positive(options.get(1), "limit", images.len())?;
            labels.truncate(limit);
            if options.get(2) == Some(output) {
                return Err("training output and trace must use different paths".into());
            }
            let mut model = Classifier::load(weights, true)?;
            train(
                &mut model,
                &images,
                &labels,
                epochs,
                batch_size,
                options.get(2),
            )?;
            write_checkpoint(output, model.named_parameters())
        }
        _ => Err(USAGE.into()),
    }
}

fn positive(value: Option<&String>, name: &str, default: usize) -> CommandResult<usize> {
    let value = match value {
        Some(value) => value
            .parse()
            .map_err(|_| format!("{name} must be a positive integer"))?,
        None => default,
    };
    if value == 0 {
        return Err(format!("{name} must be positive").into());
    }
    Ok(value)
}

fn predict(model: &Classifier, images: &Images, limit: usize) -> CommandResult {
    let mut output = BufWriter::new(io::stdout().lock());
    for start in (0..limit).step_by(BATCH_SIZE) {
        let batch = images.batch(start, (start + BATCH_SIZE).min(limit))?;
        let logits = model.forward(&batch)?;
        for row in logits.data().chunks_exact(CLASSES) {
            writeln!(output, "{}", class(row))?;
        }
    }
    output.flush()?;
    Ok(())
}

fn evaluate(
    model: &Classifier,
    images: &Images,
    labels: &[usize],
    batch_size: usize,
    logits_path: Option<&String>,
) -> CommandResult {
    if labels.is_empty() {
        return Err("evaluation requires at least one image".into());
    }
    let mut logits_out = logits_path
        .map(File::create)
        .transpose()?
        .map(BufWriter::new);
    let warmup = images.batch(0, batch_size.min(labels.len()))?;
    std::hint::black_box(model.forward(&warmup)?);
    let mut elapsed = Duration::ZERO;
    let mut correct = 0;
    let mut batches = 0;
    for (index, targets) in labels.chunks(batch_size).enumerate() {
        let start = index * batch_size;
        let batch = images.batch(start, start + targets.len())?;
        let before = Instant::now();
        let logits = model.forward(&batch)?;
        elapsed += before.elapsed();
        batches += 1;
        for (row, &label) in logits.data().chunks_exact(CLASSES).zip(targets) {
            correct += usize::from(class(row) == label);
        }
        if let Some(writer) = &mut logits_out {
            for value in logits.data().iter() {
                writer.write_all(&value.to_le_bytes())?;
            }
        }
    }
    if let Some(writer) = &mut logits_out {
        writer.flush()?;
    }
    let time = elapsed.as_secs_f64();
    println!(
        "accuracy={:.4}% ({correct}/{}) forward_ms_per_batch={:.3} forward_images_per_s={:.0}",
        100.0 * correct as f64 / labels.len() as f64,
        labels.len(),
        1000.0 * time / f64::from(batches),
        labels.len() as f64 / time,
    );
    Ok(())
}

fn train(
    model: &mut Classifier,
    images: &Images,
    labels: &[usize],
    epochs: usize,
    batch_size: usize,
    trace_path: Option<&String>,
) -> CommandResult {
    if labels.is_empty() {
        return Err("training requires at least one image".into());
    }
    let optimizer = Sgd::new(LEARNING_RATE)?;
    for epoch in 0..epochs {
        let before = Instant::now();
        let mut running_loss = 0.0;
        for (index, targets) in labels.chunks(batch_size).enumerate() {
            let start = index * batch_size;
            let batch = images.batch(start, start + targets.len())?;
            for parameter in model.parameters_mut() {
                parameter.zero_grad();
            }
            let logits = model.forward(&batch)?;
            let loss = logits.cross_entropy(targets)?;
            let value = loss.data()[0];
            if !value.is_finite() {
                return Err("training loss is non-finite".into());
            }
            loss.backward()?;
            if let Some(path) = trace_path.filter(|_| epoch == 0 && index == 0) {
                write_trace(path, model, &logits, &loss)?;
            }
            optimizer.step(model.parameters_mut())?;
            running_loss += f64::from(value) * targets.len() as f64;
        }
        let seconds = before.elapsed().as_secs_f64();
        println!(
            "epoch={} mean_loss={:.6} training_images_per_s={:.0}",
            epoch + 1,
            running_loss / labels.len() as f64,
            labels.len() as f64 / seconds,
        );
    }
    Ok(())
}

fn write_trace(path: &str, model: &Classifier, logits: &Tensor, loss: &Tensor) -> CommandResult {
    let gradients: Vec<_> = model
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| {
            let gradient = parameter.grad().ok_or("missing parameter gradient")?;
            Ok((name, Tensor::new(gradient, parameter.shape(), false)?))
        })
        .collect::<CommandResult<_>>()?;
    let tensors = gradients.iter().map(|(name, tensor)| (*name, tensor));
    write_checkpoint(
        path,
        [("logits", logits), ("loss", loss)]
            .into_iter()
            .chain(tensors),
    )
}

fn write_checkpoint<'a>(
    path: &str,
    tensors: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
) -> CommandResult {
    let bytes = checkpoint::to_bytes(tensors)?;
    let temporary = Path::new(path).with_extension(format!("tmp-{}", std::process::id()));
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = file.write_all(&bytes);
    drop(file);
    if let Err(error) = result.and_then(|()| fs::rename(&temporary, path)) {
        let _ = fs::remove_file(&temporary);
        return Err(error.into());
    }
    Ok(())
}

fn class(logits: &[f32]) -> usize {
    let mut best = 0;
    for (class, &logit) in logits.iter().enumerate().skip(1) {
        if logit > logits[best] || (logit.is_nan() && !logits[best].is_nan()) {
            best = class;
        }
    }
    best
}
