"""Solve simple differential equations with a quantum circuit and a Sobolev loss of order 0, 1 or 2.

An equation is written as a residual r(t) = F(t, u, u', ...) that must vanish. The circuit u(t) is
trained to make r small at a few points and to meet the initial or boundary conditions. The exact
solution is used only to measure the error afterwards. Order 0 is the usual loss of a
physics-informed network, the mean of r^2. Order 1 adds r'^2 and order 2 adds r''^2. This needs no
extra data: r' and r'' follow from the known equation by the chain rule.
"""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from models import QuantumModel, sobolev_norm, train

# --------------------------------------------------------------------------- equations


@dataclass
class Problem:
    """An equation of order n (the highest derivative of u in it) with a known solution."""

    order: int
    residual: Callable  # r(t, u, u', ..., u^(n))
    solution: Callable  # exact u(t)
    conditions: list  # (t, k, value) means that the k-th derivative of u at t is value
    domain: tuple


def damped_wave(t, friction=0.2, frequency=2.0):
    w = jnp.sqrt(frequency**2 - friction**2)
    return jnp.exp(-friction * t) * (jnp.cos(w * t) + friction / w * jnp.sin(w * t))


PROBLEMS = {
    # u' = -u, u(0) = 1
    "decay": Problem(
        1, lambda t, u, du: du + u, lambda t: jnp.exp(-t), [(0, 0, 1.0)], (0, 4)),
    # u' = u (1 - u), u(0) = 1/2. The only nonlinear one.
    "logistic": Problem(
        1, lambda t, u, du: du - u * (1 - u), lambda t: 1 / (1 + jnp.exp(-t)), [(0, 0, 0.5)], (-4, 4)),
    # u'' + 0.4 u' + 4 u = 0, u(0) = 1, u'(0) = 0
    "oscillator": Problem(
        2, lambda t, u, du, ddu: ddu + 0.4 * du + 4 * u, damped_wave, [(0, 0, 1.0), (0, 1, 0.0)], (0, 5)),
    # -u'' = t, u(0) = u(3) = 0
    "poisson": Problem(
        2, lambda t, u, du, ddu: ddu + t, lambda t: t * (9 - t**2) / 6, [(0, 0, 0.0), (3, 0, 0.0)], (0, 3)),
}


def total_derivative(f):
    """d/dt of f(t, u, u', ...) along a curve u(t). It takes one more derivative of u than f."""
    def df(t, *u):
        return jax.jvp(f, (t, *u[:-1]), (jnp.ones_like(t), *u[1:]))[1]
    return df


def residuals(problem, order):
    """The functions r, r', ..., up to the given order."""
    functions = [problem.residual]
    for _ in range(order):
        functions.append(total_derivative(functions[-1]))
    return functions


def exact(problem, t, k=0):
    """k-th derivative of the exact solution at the points t."""
    f = problem.solution
    for _ in range(k):
        f = jax.grad(f)
    return jax.vmap(f)(jnp.asarray(t, float))


# ---------------------------------------------------------------------------- training


def function_of_t(model, domain):
    """The circuit as a function on the domain: u(params, t, order) gives [u, u', ..., u^(order)].

    The circuit has period 2 pi and the solutions are not periodic, so the domain is mapped to half a
    period, [-pi/2, pi/2]. The other half is free.
    """
    slope = np.pi / (domain[1] - domain[0])

    def u(params, t, order):
        chain_rule = slope ** np.arange(order + 1)[:, None]
        return chain_rule * model.derivatives(params, slope * (np.asarray(t) - domain[0]) - np.pi / 2, order)

    return u


@dataclass
class Result:
    model: QuantumModel
    problem: Problem
    order: int
    points: np.ndarray  # where the residual was trained
    params: dict
    history: np.ndarray  # loss at each step
    errors: np.ndarray  # relative L2 errors of u, u' and u'' on a fine grid

    def curve(self, t, k=0):
        """k-th derivative of the trained u at the points t."""
        return np.array(function_of_t(self.model, self.problem.domain)(self.params, t, k)[k])

    def residual(self, t, k=0):
        """k-th derivative of the residual at the points t."""
        u = function_of_t(self.model, self.problem.domain)(self.params, t, self.problem.order + k)
        return np.array(residuals(self.problem, k)[k](jnp.asarray(t, float), *u))


def solve_seeds(model, problem, order, points=12, steps=2000, seeds=range(8), weight=1.0, rate=0.05):
    """Train one circuit for each seed, all at the same time. Returns a list of results.

    weight: weight of the initial or boundary conditions in the loss.
    """
    n, u = problem.order, function_of_t(model, problem.domain)
    t, grid = np.linspace(*problem.domain, points), np.linspace(*problem.domain, 201)
    places, derivatives, values = map(np.array, zip(*problem.conditions))
    functions = residuals(problem, order)
    truth = np.array([exact(problem, grid, k) for k in range(3)])

    def loss(params):
        curves = u(params, np.append(t, places), n + order)  # one set of circuit runs for everything
        r = [f(jnp.array(t), *curves[: n + k + 1, :points]) for k, f in enumerate(functions)]
        misses = curves[derivatives, points + np.arange(len(places))] - values
        return sobolev_norm(r) + weight * jnp.sum(misses**2)

    start = jax.tree.map(lambda *leaves: jnp.stack(leaves), *[model.init(s) for s in seeds])
    params, history = jax.jit(jax.vmap(lambda p: train(loss, p, steps, rate)))(start)

    curves = jax.jit(jax.vmap(lambda p: u(p, grid, 2)))(params)
    errors = np.sqrt(np.mean((curves - truth) ** 2, axis=2) / np.mean(truth**2, axis=1))
    return [Result(model, problem, order, t, jax.tree.map(lambda leaf: leaf[i], params), np.array(history[i]),
                   errors[i]) for i in range(len(errors))]


def solve(model, problem, order, points=12, steps=2000, seed=0, **options):
    """Train one circuit. The options are those of solve_seeds."""
    return solve_seeds(model, problem, order, points, steps, [seed], **options)[0]
