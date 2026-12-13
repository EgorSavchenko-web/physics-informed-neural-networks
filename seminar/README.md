# Physics-informed neural networks: where the physics enters

A literature review with three JAX notebooks, a written report, and a seminar presentation. The experiments compare ways of incorporating physical knowledge into learning: residual losses, hard constraints, Fourier features, loss balancing, causal weighting, neural operators, and differentiable solvers.

## Contents

| Path | Work |
|---|---|
| [notebooks/01_vanilla_pinn.ipynb](notebooks/01_vanilla_pinn.ipynb) | Damped oscillator, forward heat equation, and inverse diffusivity estimation. |
| [notebooks/02_pinn_failure_and_fixes.ipynb](notebooks/02_pinn_failure_and_fixes.ipynb) | A high-speed convection problem and a ladder of repairs. |
| [notebooks/03_operators_and_differentiable_physics.ipynb](notebooks/03_operators_and_differentiable_physics.ipynb) | DeepONet, a compact Fourier neural operator, and a differentiable wildfire inverse problem. |
| [report/main.pdf](report/main.pdf) | Literature review and experiment discussion. |
| [report/main.tex](report/main.tex), [report/refs.bib](report/refs.bib) | Report source and references. |
| [figures/](figures/) | Saved experiment figures. |

[Download the presentation](https://github.com/EgorSavchenko-web/physics-informed-neural-networks/releases/download/seminar-2026/pinn-seminar-slides.pdf).

## Run

The notebooks are seeded, CPU-only, and use analytic or locally generated ground truth. Saved outputs are included.

```bash
python -m pip install -r notebooks/requirements.txt
jupyter lab notebooks
```

To rebuild the report, run from `report/`:

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## Interpretation

The examples emphasize both successes and failure modes: training loss can disagree with solution error, hard constraints help some equations more than others, and a differentiable inverse solver can predict observations while failing to identify its latent parameters. Numerical claims and their experimental settings are documented in the notebooks and report.

Course: Introduction to Adaptive and Efficient Machine Learning, Innopolis University.
