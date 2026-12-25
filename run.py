"""Train the circuits of the figures and store errors and curves in data/results.json: python run.py

It takes about 15 minutes on one core. `python run.py fits equations` repeats only those parts.
"""

import json
import sys
from pathlib import Path

import numpy as np

from equations import PROBLEMS, exact, solve_seeds
from fitting import FULL, TARGETS, derivatives, fit_seeds
from models import QuantumModel

FILE = Path(__file__).parent / "data" / "results.json"
SEEDS = range(15)  # an odd number: the median is one of the runs
POINTS = 8
GRID = np.linspace(-1, 1, 201)
CIRCUIT = QuantumModel("strong", qubits=2, layers=3)


def rounded(values, digits=4):
    """Nested lists with a few significant digits, to keep the file small."""
    return np.vectorize(lambda v: float(f"{v:.{digits}g}"))(np.array(values)).tolist()


def median_run(results):
    """The run whose error of u is the median of all the seeds."""
    return sorted(results, key=lambda r: r.errors[0])[len(results) // 2]


def fit_target(name, model=CIRCUIT, points=POINTS, **options):
    """For the losses of order 0, 1, 2: errors of all the seeds, and data and curves of the median run."""
    losses = []
    for order in range(3):
        results = fit_seeds(model, TARGETS[name], order, points, seeds=SEEDS, **options)
        r = median_run(results)
        losses.append({"errors": rounded([r.errors for r in results]), "points": rounded(r.points),
                       "data": rounded(r.data), "curves": rounded([r.curve(GRID, k) for k in range(3)])})
    return {"exact": rounded(derivatives(TARGETS[name], GRID, 2)), "losses": losses}


def fits():
    return {name: fit_target(name) for name in TARGETS}


def few_points():
    return {name: fit_target(name, points=4) for name in TARGETS}


def ansatze():
    return {ansatz: {name: fit_target(name, QuantumModel(ansatz, 2, 3)) for name in ("bump", "step")}
            for ansatz in ("simple", "product")}


def limits():
    """Noise on the values or on the derivatives, data on the full period, and the plain Sobolev norm."""
    return {"noisy values": fit_target("wave", noise=(0.1, 0, 0)),
            "noisy derivatives": fit_target("wave", noise=(0, 0.5, 0.5)),
            "full period": fit_target("exponential", points=2 * POINTS, domain=FULL),
            "plain norm": fit_target("step", balance=False)}


def data():
    """Errors of all the seeds for each target, number of points and loss."""
    return {name: {str(points): [rounded([r.errors for r in fit_seeds(CIRCUIT, target, order, points, seeds=SEEDS)])
                                 for order in range(3)] for points in (4, 6, 8, 12, 16, 24, 36)}
            for name, target in TARGETS.items()}


def equations():
    """Errors of all the seeds, and curves, residual and loss of the median run, with 6 and 12 points."""
    table = {}
    for points in (6, 12):
        table[points] = {}
        for name, problem in PROBLEMS.items():
            t, losses = np.linspace(*problem.domain, 201), []
            for order in range(3):
                results = solve_seeds(CIRCUIT, problem, order, points, seeds=SEEDS)
                r = median_run(results)
                losses.append({"errors": rounded([r.errors for r in results]), "points": rounded(r.points),
                               "curves": rounded([r.curve(t, k) for k in range(3)]),
                               "residual": rounded(r.residual(t)), "history": rounded(r.history[::20])})
            table[points][name] = {"t": rounded(t), "exact": rounded([exact(problem, t, k) for k in range(3)]),
                                   "losses": losses}
    return table


PARTS = {f.__name__: f for f in (fits, few_points, ansatze, limits, data, equations)}

if __name__ == "__main__":
    stored = json.loads(FILE.read_text()) if FILE.exists() else {}
    for part in sys.argv[1:] or PARTS:
        stored[part] = PARTS[part]()
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_text(json.dumps(stored))
        print("done:", part, flush=True)
