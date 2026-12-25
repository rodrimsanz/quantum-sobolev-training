import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from equations import PROBLEMS, Problem, exact, function_of_t, residuals, solve, solve_seeds
from models import QuantumModel


@pytest.fixture(scope="module")
def model():
    return QuantumModel("strong", qubits=1, layers=4)


@pytest.mark.parametrize("name", PROBLEMS)
def test_exact_solution_has_zero_residual_and_meets_the_conditions(name):
    problem = PROBLEMS[name]
    t = jnp.linspace(*problem.domain, 9)
    for k, r in enumerate(residuals(problem, 2)):
        u = [exact(problem, t, j) for j in range(problem.order + k + 1)]
        np.testing.assert_allclose(r(t, *u), 0, atol=1e-10)
    for s, k, value in problem.conditions:
        np.testing.assert_allclose(exact(problem, [s], k), value, atol=1e-12)


@pytest.mark.parametrize("name", PROBLEMS)
def test_residual_derivatives_match_symbolic_ones(name):
    problem, s = PROBLEMS[name], sp.Symbol("s")
    curve = sp.sin(s) * sp.exp(s / 3) + s**2  # any smooth curve, not a solution
    r = problem.residual(s, *[curve.diff(s, k) if k else curve for k in range(problem.order + 1)])
    t = np.linspace(0.1, 2, 5)
    for k, function in enumerate(residuals(problem, 2)):
        u = [sp.lambdify(s, sp.diff(curve, s, j))(t) for j in range(problem.order + k + 1)]
        np.testing.assert_allclose(function(jnp.array(t), *u), sp.lambdify(s, sp.diff(r, s, k))(t), rtol=1e-9)


def test_domain_is_mapped_to_half_a_period(model):
    params, slope = model.init(1), np.pi / 5
    u = function_of_t(model, (0, 5))(params, np.linspace(0, 5, 6), 2)
    for k in range(3):
        np.testing.assert_allclose(u[k], slope**k * model(params, np.linspace(-np.pi / 2, np.pi / 2, 6), k))


def test_loss_is_the_sobolev_norm_of_the_residual_plus_the_conditions(model):
    r = solve(model, PROBLEMS["oscillator"], order=2, points=5, steps=1, seed=3, weight=7.0, rate=0.0)
    expected = sum(np.mean(r.residual(r.points, k) ** 2) for k in range(3))
    expected += 7 * ((r.curve([0])[0] - 1) ** 2 + r.curve([0], 1)[0] ** 2)
    np.testing.assert_allclose(r.history[0], expected)


def test_training_solves_the_decay_equation_without_seeing_the_solution(model):
    problem = PROBLEMS["decay"]
    results = solve_seeds(model, problem, order=1, points=8, steps=1000, seeds=[0, 1, 2])
    assert np.median([r.errors[0] for r in results]) < 0.05
    # the same run with a wrong "solution" gives the same circuit
    blind = Problem(problem.order, problem.residual, jnp.cos, problem.conditions, problem.domain)
    result = solve(model, blind, order=1, points=8, steps=1000, seed=0)
    t = np.linspace(0, 4, 5)
    np.testing.assert_allclose(result.curve(t), results[0].curve(t), atol=1e-6)
