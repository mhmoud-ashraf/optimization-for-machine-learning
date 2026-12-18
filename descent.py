"""Compare fixed steps with Armijo backtracking on a diagonal quadratic."""

import torch


def torch_func(x):
    return (x[0] ** 2 + 3 * x[1] ** 2 + 4 * x[2] ** 2
            + 5 * x[3] ** 2 + 12 * x[4] ** 2)


def gradient_descent_step(objective, current_iterate, step_size):
    # Start a fresh graph so repeated trials never reuse accumulated gradients.
    x = current_iterate.detach().requires_grad_()
    objective(x).backward()
    with torch.no_grad():
        return x - step_size * x.grad


def gradient_descent(objective, current_iterate, step_size, number_of_steps):
    fval_list = [objective(current_iterate).item()]
    for _ in range(number_of_steps):
        current_iterate = gradient_descent_step(objective, current_iterate, step_size)
        fval_list.append(objective(current_iterate).item())
    return current_iterate, fval_list


def armijo_step(objective, current_iterate, previous_step_size):
    x = current_iterate.detach().requires_grad_()
    f = objective(x)
    f.backward()
    with torch.no_grad():
        squared_norm = torch.dot(x.grad, x.grad)
        step_size = 2 * previous_step_size
        for _ in range(60):
            candidate = x - step_size * x.grad
            if objective(candidate) <= f - 0.01 * step_size * squared_norm:
                return candidate, step_size
            step_size *= 0.5
    raise RuntimeError("Backtracking failed to find sufficient decrease")


def compare(steps=20):
    start = torch.ones(5, dtype=torch.float64)
    grid = [0.1, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.01, 0.001]
    trials = {rate: gradient_descent(torch_func, start, rate, steps)[1] for rate in grid}
    x, rate = start, 1.0
    history = [torch_func(x).item()]
    for _ in range(steps):
        x, rate = armijo_step(torch_func, x, rate)
        history.append(torch_func(x).item())
    return trials, history


if __name__ == "__main__":
    trials, history = compare()
    for rate, values in trials.items():
        print(f"Fixed step {rate:5g}   final loss {values[-1]:.8g}")
    print(f"Armijo backtracking  final loss {history[-1]:.8g}")
