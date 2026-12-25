"""Draw the figures of the README from data/results.json: python make_figures.py"""

import json
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch

from models import QuantumModel
from run import CIRCUIT, FILE, GRID
from style import CORAL, GREY, INK, MUSTARD, SKY, SLATE, TEAL, dots, use_style

FOLDER = Path(__file__).parent / "figures"
PALE = "#cfcfcf"  # wide line behind the others: the exact function
LOSSES = (("values only", CORAL, "o"), ("Sobolev 1", MUSTARD, "s"), ("Sobolev 2", TEAL, "D"))
DERIVATIVES = ("$u$", "$u'$", "$u''$")


def results():
    return json.loads(FILE.read_text())


def percent_axis(ax):
    ax.yaxis.set_major_formatter(lambda value, _: f"{100 * value:g}%")
    ax.grid(axis="y", color="#e8e8e8", lw=0.8)


def exact(ax, x, y):
    ax.plot(x, y, color=PALE, lw=7, solid_capstyle="round", label="exact")


# ------------------------------------------------------------------------------- idea


def idea():
    """Two circuits with almost the same values and very different derivatives."""
    case = results()["fits"]["exponential"]
    titles = ("Both circuits match the values", "The slopes are not the same", "The second derivatives are far apart")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for k, ax in enumerate(axes):
        exact(ax, GRID, case["exact"][k])
        for order in (0, 2):
            name, color, _ = LOSSES[order]
            ax.plot(GRID, case["losses"][order]["curves"][k], color=color, label=f"trained on {name}")
        ax.set(title=titles[k], xlabel="x")
        ax.set_ylabel(DERIVATIVES[k], rotation=0, labelpad=10)
    points = case["losses"][0]
    axes[0].plot(points["points"], points["data"][0], ls="", label="training points", **dots("white"))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig


# ---------------------------------------------------------------------------- circuits


def gate(ax, x, y, text="", color=SKY, width=0.62, height=0.62):
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, fc=color, ec=INK, lw=1.3,
                                boxstyle="round,pad=0,rounding_size=0.1", zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=12, zorder=4)


def meter(ax, x, y):
    gate(ax, x, y, color="white")
    ax.add_patch(Arc((x, y - 0.12), 0.38, 0.38, theta1=0, theta2=180, ec=INK, lw=1.3, zorder=4))
    ax.plot([x, x + 0.14], [y - 0.12, y + 0.15], color=INK, lw=1.3, zorder=4)


def cnot(ax, x):
    ax.plot([x, x], [-0.14, 1], color=INK, lw=1.3, zorder=4)
    ax.plot(x, 1, "o", color=INK, ms=6, zorder=4)
    ax.add_patch(Circle((x, 0), 0.14, fc="white", ec=INK, lw=1.3, zorder=3))
    ax.plot([x - 0.14, x + 0.14], [0, 0], color=INK, lw=1.3, zorder=4)


def wires(ax, start, end):
    for y in (0, 1):
        ax.plot([start, end], [y, y], color=INK, lw=1.3, zorder=1)
    ax.set(xlim=(start - 0.75, end + 0.4), ylim=(-0.5, 1.6), aspect="equal")
    ax.axis("off")


def draw_circuit(ax, layers=3):
    end = 1.5 * layers + 1.2
    wires(ax, -0.5, end)
    for y in (0, 1):
        ax.text(-0.6, y, r"$|0\rangle$", ha="right", va="center")
        meter(ax, end, y)
    for layer in range(layers + 1):
        gate(ax, 1.5 * layer, 0.5, f"$W_{layer}$", height=1.62)
        if layer:
            for y in (0, 1):
                gate(ax, 1.5 * layer - 0.75, y, "$x$", MUSTARD)


def draw_block(ax, ansatz):
    wires(ax, -0.6, 1.5)
    for y in (0, 1):
        gate(ax, 0, y, "$R_Y$" if ansatz == "simple" else "$R$")
    if ansatz != "product":
        cnot(ax, 0.9)
    ax.set_title(f"W: {ansatz}")


def circuits():
    """The circuit and its three blocks. Below: its frequencies, and a derivative without finite differences."""
    fig = plt.figure(figsize=(11, 5.8))
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.7))
    axes = top.subplots(1, 4, width_ratios=(3, 1, 1, 1))
    draw_circuit(axes[0])
    axes[0].set_title("The input x enters several times, between trainable blocks W")
    for ax, ansatz in zip(axes[1:], ("simple", "strong", "product")):
        draw_block(ax, ansatz)

    left, right = bottom.subplots(1, 2, width_ratios=(1, 1.35))
    for ansatz, color, marker, shift in (("simple", SLATE, "s", -0.12), ("strong", TEAL, "D", 0.12),
                                         ("product", MUSTARD, "o", 0)):
        model = QuantumModel(ansatz, 2, 3)
        size = np.mean([np.abs(model.coefficients(model.init(seed))) for seed in range(40)], axis=0)
        size = size[model.max_frequency:]
        left.semilogy(np.arange(len(size)) + shift, size, ls="", label=ansatz, **{**dots(color), "marker": marker})
    left.set(title="Frequencies that each ansatz can produce", xlabel="frequency k", ylabel="average $|c_k|$",
             xticks=range(7))
    left.legend(loc="lower left")

    model = QuantumModel("strong", 2, 3)
    params = model.init(4)
    x, nodes = np.linspace(-np.pi, np.pi, 400), (model.nodes + np.pi) % (2 * np.pi) - np.pi
    slope = jax.vmap(jax.grad(lambda t: model.run(params, t[None])[0]))
    right.plot(x, model(params, x), color=CORAL, label="$f$")
    right.plot(nodes, model.run(params, nodes), ls="", label="13 runs of the circuit", **dots(CORAL))
    right.plot(x, model(params, x, 1), color=SLATE, label="$f'$ from the same 13 runs")
    check = np.linspace(-3, 3, 13)
    right.plot(check, slope(check), ls="", label="$f'$ by automatic differentiation", **{**dots("white"), "marker": "s"})
    right.set(title="The derivative is exact", xlabel="x", ylim=(-0.85, 0.95))
    right.legend(loc="upper left", ncols=2, fontsize=10)
    return fig


# --------------------------------------------------------------------------- functions


def curves(ax, x, case, k, plain="values only"):
    """The k-th derivative of the exact function and of the trained circuits (median run of each loss).

    plain: name of the loss of order 0 in the legend.
    """
    exact(ax, x, case["exact"][k])
    for order, (name, color, _) in enumerate(LOSSES):
        ax.plot(x, case["losses"][order]["curves"][k], color=color, label=name if order else plain)


def seeds(ax, position, case, k, width=0.22):
    """Error of the k-th derivative for the three losses: all the seeds (small) and the median (large)."""
    for order, (name, color, marker) in enumerate(LOSSES):
        errors = np.array(case["losses"][order]["errors"])[:, k]
        x = position + width * (order - 1)
        ax.semilogy(np.full(len(errors), x), errors, ls="", marker="_", color=color, ms=8, mew=1.3, alpha=0.8)
        ax.semilogy(x, np.median(errors), ls="", label=name if position == 0 else None,
                    **{**dots(color), "marker": marker})


def functions():
    """Fits of the four functions with 8 points, and their first two derivatives."""
    table = results()["fits"]
    fig, axes = plt.subplots(3, len(table), figsize=(11, 7), sharex=True)
    for column, (name, case) in zip(axes.T, table.items()):
        for k, ax in enumerate(column):
            curves(ax, GRID, case, k)
        points = case["losses"][0]
        column[0].plot(points["points"], points["data"][0], ls="", label="training points", **dots("white", ms=5))
        column[0].set_title(name)
        column[2].set_xlabel("x")
    for ax, label in zip(axes[:, 0], DERIVATIVES):
        ax.set_ylabel(label, rotation=0, labelpad=12, fontsize=14)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    return fig


def errors(table):
    """Relative errors of u, u' and u'' for each case of the table."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for k, ax in enumerate(axes):
        for position, case in enumerate(table.values()):
            seeds(ax, position, case, k)
        ax.set(title=f"Error of {DERIVATIVES[k]}", xticks=range(len(table)))
        ax.set_xticklabels(table, fontsize=10)
        percent_axis(ax)
    axes[0].set_ylabel("relative error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


def function_errors():
    return errors(results()["fits"])


def few_points():
    """Fits with 4 points, and the error against the count of numbers that the loss uses."""
    stored = results()
    fig = plt.figure(figsize=(11, 6.4))
    top, bottom = fig.subfigures(2, 1)
    for ax, (name, case) in zip(top.subplots(1, 4), stored["few_points"].items()):
        curves(ax, GRID, case, 0)
        points = case["losses"][0]
        ax.plot(points["points"], points["data"][0], ls="", label="training points", **dots("white"))
        ax.set(title=f"{name}, 4 points", xlabel="x")
    handles = ax.get_legend_handles_labels()
    axes = bottom.subplots(1, 4, sharey=True)
    for ax, (name, by_points) in zip(axes, stored["data"].items()):
        for order, (_, color, marker) in enumerate(LOSSES):
            numbers = [int(points) * (order + 1) for points in by_points]
            median = [np.median(np.array(by_loss[order])[:, 0]) for by_loss in by_points.values()]
            shown = np.array(numbers) <= 36
            ax.loglog(np.array(numbers)[shown], np.array(median)[shown], **{**dots(color, ms=6), "marker": marker})
        ax.set(xlabel="numbers in the loss", xticks=(4, 8, 16, 32), xticklabels=(4, 8, 16, 32), xlim=(3.5, 42))
        ax.minorticks_off()
        percent_axis(ax)
    axes[0].set_ylabel("error of $u$")
    fig.legend(*handles, loc="outside lower center", ncols=5)
    return fig


def ansatze():
    """The same two fits with the three ansatze. Curves of u with the order 0 and order 2 losses."""
    stored = results()
    table = {**stored["ansatze"], "strong": stored["fits"]}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey="row")
    for column, ansatz in zip(axes.T, ("simple", "product", "strong")):
        for ax, name in zip(column, ("bump", "step")):
            curves(ax, GRID, table[ansatz][name], 0)
        column[0].set_title(ansatz)
        column[1].set_xlabel("x")
    for ax, name in zip(axes[:, 0], ("bump", "step")):
        ax.set_ylabel(name)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig


def limits():
    """Cases where the derivatives do not help or make the values worse."""
    stored = results()
    cases = stored["limits"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), width_ratios=(1, 1, 1.5))
    for ax, name, title in ((axes[0], "noisy derivatives", "Noise of 50% in the derivatives"),
                            (axes[1], "full period", "The data fill the whole period")):
        curves(ax, GRID, cases[name], 0)
        points = cases[name]["losses"][0]
        ax.plot(points["points"], points["data"][0], ls="", label="training points", **dots("white"))
        ax.set(title=title, xlabel="x", ylabel="$u$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    table = {"wave": stored["fits"]["wave"], "wave,\nnoisy $u$": cases["noisy values"],
             "wave, noisy\n$u'$ and $u''$": cases["noisy derivatives"], "exp.": stored["fits"]["exponential"],
             "exp., full\nperiod": cases["full period"]}
    for position, case in enumerate(table.values()):
        seeds(axes[2], position, case, 0)
    axes[2].set(title="Error of $u$", xticks=range(len(table)))
    axes[2].set_xticklabels(table, fontsize=10)
    percent_axis(axes[2])
    return fig


# --------------------------------------------------------------------------- equations


def residual():
    """Oscillator with 6 points: the usual loss makes the residual zero only at those points."""
    case = results()["equations"]["6"]["oscillator"]
    t, points = case["t"], np.array(case["losses"][0]["points"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    curves(axes[0], t, case, 0, "usual loss")
    axes[1].axhline(0, color=PALE, lw=7)
    for order, (name, color, marker) in enumerate(LOSSES):
        run = case["losses"][order]
        axes[1].plot(t, run["residual"], color=color)
        axes[2].semilogy(20 * np.arange(len(run["history"])), run["history"], color=color)
    axes[1].plot(points, 0 * points, ls="", label="training points", **dots("white"))
    axes[0].set(title="Solution of $u'' + 0.4u' + 4u = 0$", xlabel="t", ylabel="$u$")
    axes[1].set(title="What is left of the equation", xlabel="t", ylabel="residual $r$")
    axes[2].set(title="Loss during the training", xlabel="step", ylabel="loss")
    handles, labels = axes[0].get_legend_handles_labels()
    extra = axes[1].get_legend_handles_labels()
    fig.legend(handles + extra[0], labels + extra[1], loc="outside lower center", ncols=5)
    return fig


def equations():
    """Solutions of all the equations with 6 points, and the relative errors with 6 and 12 points."""
    stored = results()["equations"]
    fig, axes = plt.subplots(3, len(stored["6"]), figsize=(11, 7.6), height_ratios=(1.2, 1, 1))
    for column, (name, case) in zip(axes.T, stored["6"].items()):
        curves(column[0], case["t"], case, 0, "usual loss")
        column[0].set(title=name, xlabel="t")
        for ax, points in zip(column[1:], ("6", "12")):
            for k in range(3):
                seeds(ax, k, stored[points][name], k)
            ax.set(xticks=range(3), xticklabels=DERIVATIVES)
            percent_axis(ax)
    axes[0, 0].set_ylabel("$u$")
    axes[1, 0].set_ylabel("error, 6 points")
    axes[2, 0].set_ylabel("error, 12 points")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return fig


FIGURES = {f.__name__: f for f in (idea, circuits, functions, function_errors, few_points, ansatze, limits,
                                  residual, equations)}

if __name__ == "__main__":
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw()
        fig.savefig(FOLDER / f"{name}.png")
        plt.close(fig)
