# PINN — 1D Viscous Burgers' Equation (FDM vs. PyTorch PINN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MPS_Accelerated-000000?logo=apple&logoColor=white)](https://pytorch.org/docs/stable/notes/mps.html)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

Physics-Informed Neural Network (PINN) solver for the **1D viscous Burgers' equation** in PyTorch, benchmarked against a vectorized **Finite Difference Method (FDM)** reference solver and optimized for **Apple Silicon (Metal / MPS)** with automatic fallback to CUDA and CPU.

---

## Problem Formulation

We solve the 1D viscous Burgers' equation combining nonlinear advection and viscous diffusion:

$$
\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \qquad x \in [0, 2], \quad t \in [0, 0.48]
$$

with viscosity $`\nu = \dfrac{0.01}{\pi} \approx 3.183 \times 10^{-3}`$ and:

- **Initial condition:** $`u(x, 0) = \sin(\pi x)`$
- **Dirichlet boundary conditions:** $`u(0, t) = 0, \quad u(2, t) = 0`$

As time evolves toward $`t = 0.48`$, nonlinear advection steepens the sine wave into a sharp shock-like gradient near $`x = 1`$.

---

## Key Improvements & Fixes

This notebook is rebuilt locally from [Adarsh Gouda's Burgers' FDM vs. PINN tutorial](https://adarshgouda.github.io/html_pages/Burgers_FDM_PINN.html) and includes several mathematical and engineering fixes over the original version:

- **Correct second-derivative autograd** ($`u_{xx}`$): `loss_pde` differentiates $`u_x`$ alone rather than differentiating the full Jacobian $`[u_x, u_t]`$ with `ones(N, 2)` (which previously computed $`u_{xx} + u_{xt}`$ instead of $`u_{xx}`$). Includes a built-in sanity check on $`u(x, t) = x \cdot t`$.
- **Vectorized, stability-checked FDM solver:** Replaced nested scalar PyTorch loops with vectorized `float64` NumPy operations, sign-aware first-order upwind advection (handling $`u < 0`$ on $`x \in (1, 2)`$), exact grid-aligned $`\Delta t = (t_{\max} - t_{\min}) / (N_t - 1)`$, substepping (`FDM_SUBSTEPS = 2`), and an explicit stability assertion ($`2r + \text{CFL} \le 1`$).
- **Apple Silicon (MPS) & GPU acceleration:** Automatically selects `mps` → `cuda` → `cpu` with `PYTORCH_ENABLE_MPS_FALLBACK=1`, uses `float32` throughout, moves datasets to the target device once before training, and eliminates redundant double loss evaluation per epoch.
- **Better PINN conditioning & inference:** Normalizes $`(x, t)`$ inputs to $`[-1, 1]`$ via registered model buffers (`lb`, `ub`), runs batched `@torch.no_grad()` inference over the 1,001,000-point grid ($`1001 \times 1000`$), saves portable `state_dict` checkpoints + CSV training logs, and fixes the animation bug that previously overwrote the `PINN` model variable.

---

## Method & Architecture Overview

| Component | Configuration |
| :--- | :--- |
| **FDM Reference Grid** | $`N_x = 1001`$ ($`\Delta x = 0.002`$), $`N_t = 1000`$ ($`\Delta t \approx 4.805 \times 10^{-4}`$), 2 substeps ($`2r + \text{CFL} = 0.502`$) |
| **PINN Architecture** | Fully connected MLP `[2, 32, 128, 16, 128, 32, 1]` (12,721 parameters), `Tanh` activations, Xavier normal init |
| **Input Scaling** | Linear mapping from $`[x_{\min}, x_{\max}] \times [t_{\min}, t_{\max}]`$ to $`[-1, 1]^2`$ |
| **Training Points** | $`N_{\text{IC}} = 1{,}000`$, $`N_{\text{BC}} = 1{,}000`$, $`N_{\text{PDE}} = 30{,}000`$ via Latin Hypercube Sampling (`pyDOE.lhs`) + IC/BC = **32,000** collocation points |
| **Loss Function** | $`\mathcal{L} = \mathcal{L}_{\text{IC}} + \mathcal{L}_{\text{BC}} + \mathcal{L}_{\text{PDE}}`$ (unweighted MSE) |
| **Optimization** | `Adam` ($`\text{lr}_0 = 10^{-3}`$), `ExponentialLR` ($`\gamma = 0.985`$, stepped every 100 epochs), **10,000 epochs** |

---

## Training Results

Measured on **Apple Silicon GPU (`mps`)** with PyTorch 2.15.0 (`Burgers_FDM_PINN_fixed.ipynb`):

| Metric | Value |
| :--- | :--- |
| **FDM Solve Time** | `< 0.1 s` |
| **PINN Training Time (10,000 epochs)** | `529.9 s` (`53.0 ms/epoch`) |
| **Final `IC_Loss`** | `7.4932e-04` |
| **Final `BC_Loss`** | `4.2853e-06` |
| **Final `PDE_Loss`** | `7.6272e-04` |
| **Final `Total_Loss`** | `1.5163e-03` |
| **Final `Test_Loss` (MSE vs. FDM)** | `1.0990e-03` ($`\text{RMSE} \approx 0.0332`$) |

---

## Project Structure

```text
PINN/
├── Burgers_FDM_PINN_fixed.ipynb  # Main notebook (fixed autograd + MPS/CUDA optimized)
├── requirements.txt              # Python dependencies
├── results/                      # Output directory for plots, CSV logs, checkpoints, and GIFs
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/TPOJL/PINN.git
cd PINN
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `pyDOE` is intentionally pinned to `0.3.8` because `pyDOE 1.x` renamed the Python import package to `pydoe`, while the notebook imports `from pyDOE import lhs`.

### 3. Run the notebook

Open `Burgers_FDM_PINN_fixed.ipynb` in VS Code (selecting `.venv` as the kernel) or launch JupyterLab:

```bash
jupyter lab Burgers_FDM_PINN_fixed.ipynb
```

Execute all cells from top to bottom. Training artifacts will be written automatically to `results/`:

- `LOSS_CURVES_RMSE_<rmse>_Epochs_<N>_lr_<lr>.png` — log-scale loss & learning-rate curves
- `LOSS_CURVES_RMSE_<rmse>_Epochs_<N>_lr_<lr>.csv` — full training history table
- `Result_RMSE_<rmse>_Epochs_<N>_lr_<lr>.png` — 1D comparison at $`t = 0.48`$ (IC vs. FDM vs. PINN)
- `Result_RMSE_<rmse>_Epochs_<N>_lr_<lr>.pth` — portable checkpoint (`state_dict`, `layers_list`, `viscosity`)
- `1dBurgers_time_evolution.gif` — time-evolution animation of FDM vs. PINN ($`t \in [0, 0.48]`$)

---

## Loading a Saved Checkpoint

```python
import torch

ckpt = torch.load("results/<checkpoint_file>.pth", map_location="cpu")
model = u_NN(ckpt["layers_list"], lb, ub)
model.load_state_dict(ckpt["state_dict"])
model.to(device).eval()
```

---

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2017). *Physics-Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations*. [arXiv:1711.10561](https://arxiv.org/abs/1711.10561)
- Original tutorial: Adarsh Gouda, *Solving 1D Burgers' Equation — Finite Difference vs Neural Network*, [adarshgouda.github.io](https://adarshgouda.github.io/html_pages/Burgers_FDM_PINN.html)
