use rutorch::{nn::Linear, optim::Sgd, Result, Tensor};

fn main() -> Result<()> {
    let trace = std::env::args().any(|arg| arg == "--trace");
    let input = Tensor::new(vec![0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2], false)?;
    let labels = [0, 1, 1, 0];
    let mut hidden = Linear::new(
        2,
        4,
        vec![0.3, 0.4, -0.2, 0.7, 0.6, -0.1, -0.4, -0.3],
        Some(vec![-0.2, 0.1, 0.2, 0.4]),
    )?;
    let mut output = Linear::new(
        4,
        2,
        vec![0.1, -0.3, 0.2, 0.4, -0.2, 0.3, 0.4, -0.5],
        Some(vec![0., 0.]),
    )?;
    let optimizer = Sgd::new(0.2)?;

    for epoch in 0..400 {
        for parameter in hidden.parameters_mut().chain(output.parameters_mut()) {
            parameter.zero_grad();
        }
        let logits = output.forward(&hidden.forward(&input)?.relu())?;
        let loss = logits.cross_entropy(&labels)?;
        loss.backward()?;
        if trace && epoch == 0 {
            println!("initial_logits {:?}", logits.data());
            println!("initial_loss {:?}", loss.data());
            println!(
                "initial_hidden_weight_grad {:?}",
                hidden.weight().grad().unwrap()
            );
            println!(
                "initial_hidden_bias_grad {:?}",
                hidden.bias().unwrap().grad().unwrap()
            );
            println!(
                "initial_output_weight_grad {:?}",
                output.weight().grad().unwrap()
            );
            println!(
                "initial_output_bias_grad {:?}",
                output.bias().unwrap().grad().unwrap()
            );
        } else if !trace && epoch % 100 == 0 {
            println!("Epoch {epoch:3}  loss {:.6}", loss.data()[0]);
        }
        optimizer.step(hidden.parameters_mut().chain(output.parameters_mut()))?;
    }

    let logits = output.forward(&hidden.forward(&input)?.relu())?;
    let loss = logits.cross_entropy(&labels)?.data()[0];
    let predictions: Vec<_> = logits
        .data()
        .chunks_exact(2)
        .map(|row| usize::from(row[1] > row[0]))
        .collect();
    if trace {
        println!("final_loss {:?}", [loss]);
        println!("final_hidden_weight {:?}", hidden.weight().data());
        println!("final_hidden_bias {:?}", hidden.bias().unwrap().data());
        println!("final_output_weight {:?}", output.weight().data());
        println!("final_output_bias {:?}", output.bias().unwrap().data());
        println!("predictions {predictions:?}");
    } else {
        println!("Final loss {loss:.6}");
        println!("Predictions {predictions:?}");
    }
    Ok(())
}
