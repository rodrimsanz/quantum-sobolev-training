import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models import ANSATZE, QuantumModel, sobolev_norm, train

X = np.array([-2.9, -1.1, 0.0, 0.4, 2.0])


def random_model(ansatz, qubits, layers, seed=1):
    model = QuantumModel(ansatz, qubits, layers)
    return model, {**model.init(seed), "scale": 1.7, "shift": -0.3}


@pytest.mark.parametrize("ansatz", ANSATZE)
@pytest.mark.parametrize("qubits, layers", [(1, 3), (3, 2)])
def test_series_from_the_nodes_is_the_circuit(ansatz, qubits, layers):
    model, params = random_model(ansatz, qubits, layers)
    assert np.allclose(model(params, X), model.run(params, X), atol=1e-12)


@pytest.mark.parametrize("ansatz, highest", [("simple", 4), ("strong", 4), ("product", 2)])
def test_highest_frequency(ansatz, highest):
    """Two qubits, two layers: K = 4 with entanglement and 2 without. 11 points resolve up to 5."""
    model, params = random_model(ansatz, 2, 2)
    spectrum = np.abs(np.fft.rfft(model.run(params, 2 * np.pi * np.arange(11) / 11))) / 11
    assert model.max_frequency == highest
    assert spectrum[highest] > 1e-4 and np.all(spectrum[highest + 1:] < 1e-12)


def test_one_qubit_formula():
    """RY(a), RZ(x), RY(b) on one qubit: <Z> = cos(a) cos(b) - sin(a) sin(b) cos(x)."""
    a, b = 0.7, 1.9
    params = {"theta": jnp.array([[[a]], [[b]]]), "scale": 1.0, "shift": 0.0}
    formula = np.cos(a) * np.cos(b) - np.sin(a) * np.sin(b) * np.cos(X)
    assert np.allclose(QuantumModel("simple", 1, 1)(params, X), formula, atol=1e-12)


def test_derivatives_against_automatic_differentiation():
    """The other side differentiates the circuit itself, gate by gate."""
    model, params = random_model("strong", 1, 3)
    f = lambda x: model.run(params, x[None])[0]
    for k in (1, 2, 3):
        f = jax.grad(f)
        assert np.allclose(model(params, X, k), jax.jit(jax.vmap(f))(X), atol=1e-10)


def test_only_the_simple_ansatz_is_even():
    for ansatz in ANSATZE:
        model, params = random_model(ansatz, 2, 3)
        assert np.allclose(model(params, X), model(params, -X), atol=1e-12) == (ansatz == "simple")


def test_sobolev_norm():
    errors = [jnp.array([1.0, 3.0]), jnp.array([2.0, 0.0])]
    assert sobolev_norm(errors[:1]) == 5
    assert sobolev_norm(errors) == 7
    assert sobolev_norm(errors, (1, 0.5)) == 6


def test_train_finds_the_minimum():
    params, history = train(lambda p: jnp.sum((p - 2) ** 2), jnp.zeros(3), steps=300)
    assert np.allclose(params, 2, atol=1e-3)
    assert history.shape == (300,) and history[0] == 12
