"""Fit simple functions with a quantum circuit and a Sobolev loss of order 0, 1 or 2.

The target u lives on [-1, 1]. This interval is mapped to `domain`, the part of the period 2 pi of
the circuit that the data use. Order 0 compares only the values, order 1 also u', order 2 also u''.
So a higher order uses more data at each point: the comparison is not at equal information.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from models import ANSATZE, QuantumModel, sobolev_norm, train

HALF, FULL, POSITIVE = (-np.pi / 2, np.pi / 2), (-np.pi, np.pi), (0.0, np.pi)

TARGETS = {
    "wave": lambda x: jnp.sin(4 * x),
    "bump": lambda x: jnp.exp(-8 * x**2),
    "step": lambda x: jnp.tanh(5 * x),
    "exponential": lambda x: jnp.exp(x) - 1,
}


def derivatives(function, x, order):
    """Array [u, u', ..., u^(order)] at the points x, by automatic differentiation."""
    rows = []
    for _ in range(order + 1):
        rows.append(jax.vmap(function)(x))
        function = jax.grad(function)
    return np.array(rows)


def scaled(model, domain):
    """The model as a function of x in [-1, 1]: u(params, x, order) gives [u, u', ..., u^(order)]."""
    middle, slope = (domain[0] + domain[1]) / 2, (domain[1] - domain[0]) / 2

    def u(params, x, order):
        chain_rule = slope ** np.arange(order + 1)[:, None]
        return chain_rule * model.derivatives(params, middle + slope * x, order)

    return u


@dataclass
class Result:
    model: QuantumModel
    domain: tuple
    params: dict
    history: np.ndarray  # loss at each step
    points: np.ndarray  # training points
    data: np.ndarray  # rows u, u', ... at the training points, with the noise
    errors: np.ndarray  # relative L2 errors of u, u' and u'' on a fine grid

    def curve(self, x, order=0):
        return np.array(scaled(self.model, self.domain)(self.params, x, order)[order])


def fit_seeds(model, target, order, points=12, steps=1000, seeds=range(8), noise=0.0, domain=HALF,
              balance=True):
    """Train one circuit for each seed, all at the same time. Returns a list of results.

    noise:   standard deviation of the noise, relative to the root mean square of each quantity.
             One number, or three (for u, u' and u'').
    balance: divide each term of the loss by the mean square of its data. If False, the loss is the
             plain Sobolev norm, where the derivatives of a steep function hide the function.
    """
    u = scaled(model, domain)
    x, grid = np.linspace(-1, 1, points), np.linspace(-1, 1, 201)
    exact, truth = derivatives(target, x, order), derivatives(target, grid, 2)
    sigma = np.broadcast_to(noise, 3)[:order + 1, None] * np.sqrt(np.mean(exact**2, axis=1, keepdims=True))
    data = np.array([exact + sigma * np.random.default_rng(s).normal(size=exact.shape) for s in seeds])

    def train_one(params, data):
        weights = 1 / jnp.mean(data**2, axis=1) if balance else jnp.ones(order + 1)

        def loss(params):
            return sobolev_norm(u(params, x, order) - data, weights)

        return train(loss, params, steps)

    start = jax.tree.map(lambda *leaves: jnp.stack(leaves), *[model.init(s) for s in seeds])
    trained, history = jax.jit(jax.vmap(train_one))(start, data)

    curves = jax.jit(jax.vmap(lambda params: u(params, grid, 2)))(trained)
    errors = np.sqrt(np.mean((curves - truth) ** 2, axis=2) / np.mean(truth**2, axis=1))
    return [Result(model, domain, jax.tree.map(lambda leaf: leaf[i], trained), np.array(history[i]),
                   x, data[i], errors[i]) for i in range(len(data))]


def fit(model, target, order, points=12, steps=1000, seed=0, **options):
    """Train one circuit. The other options are those of fit_seeds."""
    return fit_seeds(model, target, order, points, steps, [seed], **options)[0]


def compare(target, ansatze=tuple(ANSATZE), orders=(0, 1, 2), qubits=2, layers=3, **options):
    """Errors for each (ansatz, order): one row for each seed; columns u, u', u''."""
    table = {}
    for ansatz in ansatze:
        for order in orders:
            results = fit_seeds(QuantumModel(ansatz, qubits, layers), target, order, **options)
            table[ansatz, order] = np.array([r.errors for r in results])
    return table
