"""Compare the Rust XOR training example with the same model in PyTorch."""

import ast
import math
from pathlib import Path
import subprocess

import torch


def main():
    torch.set_num_threads(1)
    project = Path(__file__).resolve().parents[1]
    rust_output = subprocess.check_output(
        ["cargo", "run", "--offline", "--quiet", "--example", "train", "--", "--trace"],
        cwd=project,
        text=True,
    )
    rust = {}
    for line in rust_output.splitlines():
        key, values = line.split(maxsplit=1)
        rust[key] = ast.literal_eval(values)

    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    labels = torch.tensor([0, 1, 1, 0])
    hidden = torch.nn.Linear(2, 4)
    output = torch.nn.Linear(4, 2)
    with torch.no_grad():
        hidden.weight.copy_(torch.tensor([[0.3, 0.4], [-0.2, 0.7], [0.6, -0.1], [-0.4, -0.3]]))
        hidden.bias.copy_(torch.tensor([-0.2, 0.1, 0.2, 0.4]))
        output.weight.copy_(torch.tensor([[0.1, -0.3, 0.2, 0.4], [-0.2, 0.3, 0.4, -0.5]]))
        output.bias.zero_()

    parameters = {
        "hidden_weight": hidden.weight,
        "hidden_bias": hidden.bias,
        "output_weight": output.weight,
        "output_bias": output.bias,
    }
    optimizer = torch.optim.SGD(parameters.values(), lr=0.2)
    expected = {}
    for epoch in range(400):
        optimizer.zero_grad()
        logits = output(hidden(inputs).relu())
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        if epoch == 0:
            expected["initial_logits"] = logits.flatten().tolist()
            expected["initial_loss"] = [loss.item()]
            for name, parameter in parameters.items():
                expected[f"initial_{name}_grad"] = parameter.grad.flatten().tolist()
        optimizer.step()

    with torch.no_grad():
        logits = output(hidden(inputs).relu())
        expected["final_loss"] = [torch.nn.functional.cross_entropy(logits, labels).item()]
        for name, parameter in parameters.items():
            expected[f"final_{name}"] = parameter.flatten().tolist()

    assert rust["predictions"] == logits.argmax(dim=1).tolist() == labels.tolist()
    assert rust.keys() == (expected.keys() | {"predictions"})
    max_difference = 0.0
    for key, values in expected.items():
        for actual, reference in zip(rust[key], values, strict=True):
            assert math.isclose(actual, reference, rel_tol=2e-5, abs_tol=2e-6), (
                key,
                actual,
                reference,
            )
            max_difference = max(max_difference, abs(actual - reference))

    print(
        f"PyTorch {torch.__version__} parity passed for logits, loss, gradients, "
        f"400 SGD steps, and predictions (maximum absolute difference {max_difference:.2g})."
    )


if __name__ == "__main__":
    main()
