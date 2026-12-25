# Quantum Sobolev training

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A quantum circuit can learn the values of a function and still get its slope wrong. A **Sobolev loss** also compares the derivatives. This repository shows the difference with pictures: small circuits, simple functions and simple differential equations.

![Same values, different derivatives](figures/idea.png)

*The same circuit, the same 8 points, two losses. In u both curves look right: the errors are 1.4% and 0.4%. In u'' they are 135% and 9%.*

## Three losses

| Loss | To fit a function $u$ | To solve an equation $r=0$ |
|---|---|---|
| order 0: values only, $L^2$ | $u$ | $r$, the usual loss of a physics-informed network |
| order 1: Sobolev, $H^1$ | $u$ and $u'$ | $r$ and $r'$ |
| order 2: Sobolev, $H^2$ | $u$, $u'$ and $u''$ | $r$, $r'$ and $r''$ |

Each quantity adds its mean square error at the training points:

```math
\mathcal{L}_m=\sum_{k=0}^{m} w_k\,\frac{1}{M}\sum_{i=1}^{M}\left|f^{(k)}(x_i)-u^{(k)}(x_i)\right|^2
```

- **To fit a function**, a Sobolev loss needs more data: the derivatives of the target. We divide each term by the mean square of its data, so that all of them count the same.
- **To solve an equation**, it needs no extra data. The residual $r$, for example $r=u''+0.4u'+4u$, comes from an equation that we know, and we can differentiate it.

## The model

The input $x$ enters the circuit several times, as the angle of a rotation RZ, between blocks $W$ with trainable gates. There are three versions of the block.

![Circuit, blocks, frequencies and derivatives](figures/circuits.png)

The output is a Fourier series with frequencies up to $K$. The number of times that $x$ enters fixes $K$, and the trainable gates fix the coefficients:

```math
f(x)=\sum_{k=-K}^{K}c_k(\theta)\,e^{ikx},\qquad f'(x)=\sum_{k=-K}^{K}ik\,c_k(\theta)\,e^{ikx}
```

Two qubits and three layers give $K=6$ with CNOT gates and $K=3$ without them. A series like that is fixed by its values at $2K+1=13$ points. So 13 runs of the circuit give the function and **all** its derivatives, without finite differences, and the three losses use the same circuit runs.

The formula also explains the first figure. A derivative multiplies each coefficient by its frequency: a small error at a high frequency is hard to see in $u$ and large in $u''$.

## Results: functions

Four functions, 8 points each, the `strong` circuit, 1000 steps of training.

![Fits of four functions and their derivatives](figures/functions.png)

*Median run of 15 random starts for each loss.*

![Relative errors](figures/function_errors.png)

*Relative error on the whole interval. Small lines: the 15 starts. Large markers: the median.*

### Is it only because of the extra data?

In part. With order 2, each point gives three numbers. The second row of the figure compares the losses with the same quantity of numbers.

![Four points, and the error at equal data](figures/few_points.png)

- With 4 points the plain loss goes through all of them and is wrong in between. The Sobolev losses are much better, but they use more data.
- With 12 numbers for each loss there is no winner. For the step the plain loss is clearly better (3% against 12% and 17%), because 4 or 6 points do not see where the step is.
- With 24 numbers or more, the Sobolev losses win for the four functions. More data no longer helps the plain loss at this number of training steps.

### The ansatz matters more than the loss

![The three ansatze](figures/ansatze.png)

`simple` has only real gates, and its output is always an even function: it cannot learn a step. `product` has no entangling gates and only reaches frequency 3. No loss can repair that.

## Results: equations

Here the circuit never sees the solution. It sees the equation at a few points, and the initial or boundary conditions. The first example is an oscillator with friction, with 6 points.

![Oscillator with 6 points](figures/residual.png)

*Median run of 15 random starts for each loss. The three losses are different quantities, so only their shapes can be compared in the last panel.*

The usual loss goes down to $10^{-30}$ and the solution is still wrong. The residual is zero **at the 6 points** and not between them: the circuit has 13 coefficients, and 6 points and 2 conditions do not fix them. When the loss also asks for a flat residual at those points, the error goes from 17% to less than 1%.

![Four equations with 6 and 12 points](figures/equations.png)

*Solutions with 6 points, and relative errors with 6 and 12 points. Small lines: the 15 starts. Large markers: the median.*

| Name | Equation | Error of $u$, 6 points: order 0, 1, 2 | 12 points: order 0, 1, 2 |
|---|---|---|---|
| decay | $u'=-u$ | 5.2%, **0.9%**, 1.7% | 0.4%, **0.1%**, 2.2% |
| logistic | $u'=u(1-u)$ | 0.4%, 0.3%, **0.2%** | 0.2%, 0.2%, 0.2% |
| oscillator | $u''+0.4u'+4u=0$ | 17%, **0.4%**, 0.5% | 0.2%, **0.1%**, 0.2% |
| poisson | $-u''=t$ | 3.1%, **0.8%**, 23% | **0.04%**, 0.9%, 37% |

- **With few points, order 1 is the safe choice.** It is better than the usual loss in the four equations.
- **With more points the gap closes.** With 12 points the usual loss is already good, and in the Poisson equation it is the best.
- **Order 2 can fail.** In the Poisson equation its training stops early, with a loss near 1. This loss contains the fourth derivative of $u$, where the frequency 6 counts $6^4=1296$ times more than the frequency 1.

## When it does not help

![Noise and full period](figures/limits.png)

- **Bad derivatives.** With 50% of noise in the derivatives, the error of $u$ goes from 0.7% (values only) to 17% and 12%. If only the values are noisy, exact derivatives help.
- **The wrong scale.** The circuit is periodic. Here the data use half of the period, and the circuit closes the curve in the other half. If $e^x-1$ fills the whole period, its two ends meet with different values. Then the Sobolev loss gives up the values to follow the slopes. The paper of Manzano et al. explains this effect.
- **The plain Sobolev norm.** Second derivatives can be much larger than values. Without the weights $w_k$, order 2 fits the step with an error of 9% in $u$, against 5% with the values only.

## Theory in five sentences

1. A circuit that repeats the input is a Fourier series, and with enough input gates, general trainable blocks and a general measurement it can approximate any square-integrable function: it is universal in $L^2$ (Schuld, Sweke and Meyer).
2. The idea of repeating the input, *data re-uploading*, comes from Pérez-Salinas et al., who used it to build a classifier with one qubit.
3. Manzano et al. extend the result to Sobolev spaces: a circuit can approximate a function **and** its derivatives, if the data stay strictly inside one period.
4. Sobolev training was proposed for neural networks by Czarnecki et al., and Son et al. applied it to the residual of differential equations.
5. Kyriienko, Paine and Elfving trained quantum circuits to solve differential equations with the loss that we call order 0, the one of the physics-informed networks of Raissi et al.

These theorems say that a good circuit exists. They do not say that the training finds it.

## Limits

- One variable, two qubits, exact simulation. In a real device each value has statistical noise, and a derivative multiplies the noise of frequency $k$ by $k$.
- There is no quantum advantage here. A Fourier series with 13 coefficients can be fitted with linear algebra on any laptop. The circuits are a clean place to look at the losses.
- The comparison is at a fixed number of steps, with one optimiser (Adam) and one learning rate.

## Run it

```bash
pip install -r requirements.txt
jupyter lab                 # 01_fitting.ipynb, 02_differential_equations.ipynb
python make_figures.py      # redraw the figures from data/results.json
python run.py               # train everything again (about 20 minutes)

pip install -r requirements-dev.txt
pytest
```

```python
from fitting import TARGETS, fit
from models import QuantumModel

model = QuantumModel("strong", qubits=2, layers=3)
for order in (0, 1, 2):
    result = fit(model, TARGETS["exponential"], order, points=8)
    print(order, result.errors)      # relative errors of u, u' and u''
```

| File | Content |
|---|---|
| `models.py` | Circuits, exact derivatives, Sobolev norm and training |
| `fitting.py` | Functions, data and fits |
| `equations.py` | Equations, residuals and their derivatives, solver |
| `run.py`, `data/results.json` | All the experiments of this page and their results |
| `make_figures.py`, `style.py` | Figures |
| `tests/` | Derivatives, frequencies, losses and exact solutions |

JAX is fixed to version 0.7.1, the one that this version of PennyLane supports.

## References

- M. Schuld, R. Sweke and J. J. Meyer, *Effect of data encoding on the expressive power of variational quantum-machine-learning models*, [Phys. Rev. A 103, 032430](https://doi.org/10.1103/PhysRevA.103.032430) (2021), [arXiv:2008.08605](https://arxiv.org/abs/2008.08605).
- A. Manzano, D. Dechant, J. Tura and V. Dunjko, *Approximation and Generalization Capacities of Parametrized Quantum Circuits for Functions in Sobolev Spaces*, [Quantum 9, 1658](https://doi.org/10.22331/q-2025-03-10-1658) (2025).
- A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster and J. I. Latorre, *Data re-uploading for a universal quantum classifier*, [Quantum 4, 226](https://doi.org/10.22331/q-2020-02-06-226) (2020).
- W. M. Czarnecki, S. Osindero, M. Jaderberg, G. Świrszcz and R. Pascanu, *Sobolev Training for Neural Networks*, [arXiv:1706.04859](https://arxiv.org/abs/1706.04859) (2017).
- H. Son, J. W. Jang, W. J. Han and H. J. Hwang, *Sobolev training for physics-informed neural networks*, [Commun. Math. Sci. 21, 1679](https://doi.org/10.4310/CMS.2023.v21.n6.a11) (2023), [arXiv:2101.08932](https://arxiv.org/abs/2101.08932).
- M. Raissi, P. Perdikaris and G. E. Karniadakis, *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*, [J. Comput. Phys. 378, 686](https://doi.org/10.1016/j.jcp.2018.10.045) (2019).
- O. Kyriienko, A. E. Paine and V. E. Elfving, *Solving nonlinear differential equations with differentiable quantum circuits*, [Phys. Rev. A 103, 052416](https://doi.org/10.1103/PhysRevA.103.052416) (2021).
