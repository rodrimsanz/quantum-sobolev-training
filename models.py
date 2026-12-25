"""Quantum circuits as functions of one variable, with exact derivatives of any order.

The circuit is W_0 S(x) W_1 S(x) ... S(x) W_L (data re-uploading). S(x) puts the input in a
rotation RZ(x) on every qubit, and the blocks W_l hold the trainable gates. The output is then a
Fourier series with integer frequencies 0, 1, ..., K (Schuld, Sweke and Meyer, 2021):

    K = layers * qubits   with entangling gates,
    K = layers            without them: each Z_i sees only its own qubit.

A series like that is fixed by its values at 2K + 1 points. So the circuit runs only at those
nodes, and a constant matrix gives the function and its derivatives anywhere else. There are no
finite differences.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pennylane as qml

jax.config.update("jax_enable_x64", True)

# name: (trainable angles per qubit and block, entangling gates?)
ANSATZE = {"simple": (1, True), "strong": (3, True), "product": (3, False)}


def block(angles, entangle):
    """Trainable block: a rotation on every qubit (one angle: RY, three: general), then CNOT gates."""
    n = len(angles)
    for w, a in enumerate(angles):
        if len(a) == 1:
            qml.RY(a[0], w)
        else:
            qml.Rot(*a, w)
    if entangle and n == 2:
        qml.CNOT([0, 1])
    elif entangle and n > 2:
        for w in range(n):
            qml.CNOT([w, (w + 1) % n])


@dataclass
class QuantumModel:
    """f(x) = scale * <Z_1 + ... + Z_n> / n + shift, with trainable angles, scale and shift.

    simple   RY and CNOT gates. It gives only even functions of x (cosines). Proof: RY and CNOT are
             real and RZ(-x) = conj(RZ(x)), so the state at -x is the complex conjugate of the
             state at x, and <Z> is the same for both.
    strong   general rotations and CNOT gates.
    product  general rotations, no entanglement.
    """

    ansatz: str = "strong"
    qubits: int = 2
    layers: int = 3

    def __post_init__(self):
        self.angles, self.entangle = ANSATZE[self.ansatz]
        self.max_frequency = self.layers * (self.qubits if self.entangle else 1)
        self.frequencies = np.arange(-self.max_frequency, self.max_frequency + 1)
        self.nodes = 2 * np.pi * np.arange(len(self.frequencies)) / len(self.frequencies)
        self.transform = np.exp(-1j * np.outer(self.frequencies, self.nodes)) / len(self.nodes)
        self.circuit = qml.QNode(self._gates, qml.device("default.qubit", wires=self.qubits), interface="jax")

    def _gates(self, theta, x):
        block(theta[0], self.entangle)
        for angles in theta[1:]:
            for w in range(self.qubits):
                qml.RZ(x, w)
            block(angles, self.entangle)
        return [qml.expval(qml.Z(w)) for w in range(self.qubits)]

    def init(self, seed=0):
        """Random parameters."""
        shape = (self.layers + 1, self.qubits, self.angles)
        theta = np.random.default_rng(seed).uniform(0, 2 * np.pi, shape)
        return {"theta": jnp.array(theta), "scale": jnp.array(1.0), "shift": jnp.array(0.0)}

    def run(self, params, x):
        """The function at the points x, one circuit for each point."""
        mean_z = jax.vmap(lambda point: jnp.mean(jnp.stack(self.circuit(params["theta"], point))))
        return params["scale"] * mean_z(jnp.asarray(x)) + params["shift"]

    def derivatives(self, params, x, order):
        """[f, f', ..., f^(order)] at the points x. All of them come from the same 2K + 1 circuits."""
        waves = np.exp(1j * np.outer(x, self.frequencies))
        matrices = [np.real(waves * (1j * self.frequencies) ** k @ self.transform) for k in range(order + 1)]
        return np.stack(matrices) @ self.run(params, self.nodes)

    def __call__(self, params, x, order=0):
        """The derivative of the given order at x (order 0: the function)."""
        return self.derivatives(params, x, order)[order]

    def coefficients(self, params):
        """Fourier coefficients c_{-K} ... c_K."""
        return self.transform @ self.run(params, self.nodes)


def sobolev_norm(errors, weights=None):
    """Squared H^m norm of an error e, from the list [e, e', ..., e^(m)] at the data points."""
    weights = [1.0] * len(errors) if weights is None else weights
    return sum(w * jnp.mean(e**2) for w, e in zip(weights, errors, strict=True))


def train(loss, params, steps=1000, rate=0.05):
    """Adam with a rate that goes down to zero. Returns the parameters and the loss at each step."""
    optimiser = optax.adam(optax.cosine_decay_schedule(rate, steps))

    def step(carry, _):
        params, state = carry
        value, gradient = jax.value_and_grad(loss)(params)
        updates, state = optimiser.update(gradient, state)
        return (optax.apply_updates(params, updates), state), value

    (params, _), history = jax.lax.scan(step, (params, optimiser.init(params)), length=steps)
    return params, history
