import numpy as np

from fitting import FULL, TARGETS, derivatives, fit, fit_seeds, scaled
from models import QuantumModel

X = np.linspace(-0.9, 0.9, 7)


def test_target_derivatives():
    assert np.allclose(derivatives(TARGETS["wave"], X, 2)[2], -16 * np.sin(4 * X))
    assert np.allclose(derivatives(TARGETS["bump"], X, 2)[1], -16 * X * np.exp(-8 * X**2))
    assert np.allclose(derivatives(TARGETS["step"], X, 2)[1], 5 / np.cosh(5 * X) ** 2)


def test_chain_rule_of_the_domain():
    model, h = QuantumModel("strong", 1, 2), 1e-4
    params, u = model.init(0), scaled(model, FULL)
    slope = (u(params, X + h, 0)[0] - u(params, X - h, 0)[0]) / (2 * h)
    assert np.allclose(u(params, X, 1), [model.run(params, np.pi * X), slope], atol=1e-4)


def test_sobolev_loss_improves_the_derivatives():
    """Median over 8 seeds, on half of the period and with K = 6 (one qubit, six layers)."""
    model, target = QuantumModel("strong", 1, 6), TARGETS["bump"]
    values, sobolev = [np.median([r.errors for r in fit_seeds(model, target, order, steps=500)], axis=0)
                       for order in (0, 2)]
    assert np.all(sobolev < 0.7 * values)


def test_sobolev_loss_is_worse_on_the_full_period():
    """exp(x) - 1 is not periodic: the circuit cannot match its values and its slope together."""
    model, target = QuantumModel("strong", 1, 3), TARGETS["exponential"]
    values, sobolev = [fit_seeds(model, target, order, steps=300, domain=FULL) for order in (0, 2)]
    assert np.median([r.errors[0] for r in sobolev]) > 1.5 * np.median([r.errors[0] for r in values])


def test_simple_ansatz_cannot_learn_an_odd_function():
    """The best even approximation of an odd function is zero: relative error 1."""
    result = fit(QuantumModel("simple", 1, 3), TARGETS["step"], 0, steps=300)
    assert np.isclose(result.errors[0], 1, atol=1e-2)
    assert np.allclose(result.curve(X), result.curve(-X))


def test_noise_and_seeds():
    """The noise depends only on the seed, and one seed alone gives the same result as in a group."""
    options = dict(target=TARGETS["wave"], order=1, points=8, steps=50, noise=(0.1, 0.0, 0.0))
    group = fit_seeds(QuantumModel("product", 1, 2), seeds=[3, 4], **options)
    alone = fit(QuantumModel("product", 1, 2), seed=4, **options)
    assert np.allclose(group[1].errors, alone.errors)
    assert not np.allclose(group[0].data[0], group[1].data[0])
    assert np.allclose(group[0].data[1], derivatives(TARGETS["wave"], alone.points, 1)[1])
