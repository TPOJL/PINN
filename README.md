# PINN — 1D Burgers' & 1D Wave Equations (FDM / Analytical vs. PyTorch PINN)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MPS_Accelerated-000000?logo=apple&logoColor=white)](https://pytorch.org/docs/stable/notes/mps.html)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)

Physics-Informed Neural Network (PINN) solvers in PyTorch for two fundamentally different PDEs — **1D viscous Burgers' equation** (parabolic / nonlinear convection-diffusion) and **1D wave equation** (hyperbolic / 2nd-order in time & space) — benchmarked against vectorized **Finite Difference Method (FDM)** and **exact analytical** solutions, with Apple Silicon (Metal / MPS) acceleration and automatic CPU `float64` L-BFGS fine-tuning.

---

## Notebook Overview (`Burgers_FDM_PINN_fixed.ipynb`)

The notebook is fully self-contained (starts with an automatic dependency-installation cell) and organized into two clearly separated assignments:

### Task 1 (4 pts): 1D Viscous Burgers' Equation — FDM vs. PINN

$$
\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = \nu \frac{\partial^2 u}{\partial x^2}, \qquad x \in [0, 2], \quad t \in [0, 1.0], \quad \nu = \frac{0.01}{\pi}
$$

- **Initial & boundary conditions:** $`u(x, 0) = \sin(\pi x)`$, $`u(0, t) = u(2, t) = 0`$.
- **Part 1.1 — Fixed Baseline Script:**
  - **Correct second-derivative autograd** ($`u_{xx}`$): `loss_pde` differentiates $`u_x`$ alone (no `NNxx_NNtt` mixed-derivative bug), verified by a built-in sanity check on $`u(x, t) = x \cdot t`$.
  - **Stabilized vectorized FDM (`t_max = 1.0`):** Sign-aware first-order upwind advection + central diffusion in `float64` NumPy with automatic substepping (`FDM_SUBSTEPS = 3`) enforcing the combined stability limit $`2r + \text{CFL} = 0.698 \le 1`$.
  - **PINN (`u_NN`) & Artifacts:** `Tanh` MLP `[2, 32, 128, 16, 128, 32, 1]` (12,721 parameters), input scaling to $`[-1, 1]`$, 32,000 collocation points (`pyDOE.lhs` + IC/BC), `Adam` + `ExponentialLR`, portable checkpoint save + reload verification, 3D plots, and time-evolution GIF.
- **Part 1.2 — `ReLU` Activation Study:**
  - Autograd diagnostic proving $`\max|u_{xx}| = 0.0`$ (vs. $`2.71 \times 10^{-2}`$ for `Tanh`), followed by `ReLU` training and visual/RMSE comparison against `Tanh`.
- **Part 1.3 — 4-Variable Controlled Ablation Study (9 runs, 3,000 epochs):**
  - **Network architecture:** small `[2, 20, 20, 20, 1]` (921 params) vs. bottleneck baseline `[2, 32, 128, 16, 128, 32, 1]` (12,721 params) vs. uniform `[2, 64, 64, 64, 64, 1]` (12,737 params).
  - **Optimizer:** `Adam` vs. two-stage `Adam + L-BFGS` (CPU `float64` fallback on MPS) vs. `AdamW` ($`\text{lr} = 5 \times 10^{-3}`$).
  - **Loss weights $`(w_{\text{IC}}, w_{\text{BC}}, w_{\text{PDE}})`$:** `(1, 1, 1)` vs. `(10, 10, 1)` vs. `(1, 1, 10)`.
  - **Collocation points $`N_{\text{PDE}}`$:** `2,000` vs. `10,000` vs. `30,000`.

---

### Task 2 (5 pts): 1D Wave Equation — Analytical & FDM vs. `WavePINN`

A fundamentally different hyperbolic PDE (2nd-order in both space and time; not Helmholtz):

$$
\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}, \qquad x \in [0, 1], \quad t \in [0, 1.0], \quad c = 1.0
$$

- **Initial conditions (position & velocity):** $`u(x, 0) = \sin(\pi x) + \frac{1}{2}\sin(2\pi x)`$, $`\frac{\partial u}{\partial t}(x, 0) = 0`$.
- **Boundary conditions:** $`u(0, t) = u(1, t) = 0`$.
- **Exact analytical solution:** $`u_{\text{exact}}(x, t) = \sin(\pi x)\cos(\pi c t) + \frac{1}{2}\sin(2\pi x)\cos(2\pi c t)`$.
- **Reference FDM:** Vectorized 2nd-order Leapfrog (CTCS) scheme with 2nd-order Taylor startup step and CFL check ($`\text{CFL} = 0.50 \le 1`$).
- **`WavePINN`:** 4-term physics loss (initial position, autograd initial velocity $`\partial_t u(x,0)=0`$, Dirichlet BC, and PDE residual $`u_{tt} - c^2 u_{xx} = 0`$), trained with `Adam` (5,000 epochs) + `L-BFGS` (300 iters).
- **Physical verification:** Wave energy conservation $`E(t) = \frac{1}{2}\int_0^1 (u_t^2 + c^2 u_x^2)\,dx = \frac{c^2 \pi^2}{2} \approx 4.9348`$, portable checkpoint, multi-time snapshots, and GIF animation.

---

## Observed Results (Apple Silicon M2 Pro — PyTorch 2.15.0 MPS)

### Main Benchmarks

| Task | Model / Solver | Time | RMSE vs. Reference | Max Abs Error | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Task 1.1: Burgers** | Baseline `u_NN` (`Tanh`, 10k ep.) | `372.9 s` | **`0.01514`** (vs. FDM) | `~0.28` (shock ridge) | Checkpoint reload diff `0.00e+00` |
| **Task 1.2: Burgers** | `PINN_relu` (`ReLU`, 3k ep.) | `69.7 s` | **`0.39549`** (26.1× worse) | — | $`\max|u_{xx}| = 0.0`$, plateau from ep. 1k |
| **Task 2: 1D Wave** | Leapfrog FDM (`CFL = 0.50`) | `0.002 s` | **`0.000028`** (vs. Exact) | — | 2nd-order reference solver |
| **Task 2: 1D Wave** | **`WavePINN`** (`[64×4]`, `Adam + L-BFGS`) | `127.2 s` | **`0.006376`** (Exact) / **`0.006379`** (FDM) | **`0.0165`** | Energy drift **`2.06%`**, L-BFGS cut MSE 3.4× |

### Task 1.3 Ablation Summary (1D Burgers', 3,000 epochs)

| Rank | Configuration | Group | Params | Time | `RMSE_vs_FDM` | `Max_Abs_Error` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **`Opt: AdamW (lr=5e-3)`** | Optimizer | 12,721 | `42.7 s` | **`0.05357`** | `0.9756` |
| 2 | **`Arch: Uniform [64x4]`** | Architecture | 12,737 | `30.2 s` | **`0.06831`** | `1.1346` |
| 3 | `Points: N_pde=2,000` | Collocation Pts | 12,721 | `20.1 s` | `0.07520` | `1.1257` |
| 4 | `Baseline` | Baseline | 12,721 | `42.5 s` | `0.08589` | `1.2344` |
| 5 | `Points: N_pde=30,000` | Collocation Pts | 12,721 | `108.7 s` | `0.09081` | **`0.5619`** |
| 6 | `Opt: Adam + L-BFGS` | Optimizer | 12,721 | `45.5 s` | `0.09346` | `1.4410` |
| 7 | `Weights: (10, 10, 1)` | Loss Weights | 12,721 | `42.5 s` | `0.14646` | `0.7909` |
| 8 | `Arch: Small [20x3]` | Architecture | 921 | `17.9 s` | `0.23854` | `0.8995` |
| 9 | `Weights: (1, 1, 10)` | Loss Weights | 12,721 | `42.6 s` | `0.29501` | `0.9306` |

---

## Project Structure

```text
PINN/
├── Burgers_FDM_PINN_fixed.ipynb  # Complete self-contained notebook (Setup + Task 1 + Task 2)
├── requirements.txt              # Python dependencies
├── results/                      # Generated plots, CSV logs, checkpoints (.pth), and GIFs (gitignored)
└── README.md
```

---

## Quick Start

### Option A — One-Click Setup Inside the Notebook (Recommended)

Open `Burgers_FDM_PINN_fixed.ipynb` in VS Code, JupyterLab, or Google Colab and run **Cell 1**. It automatically installs any missing packages (including `pyDOE==0.3.8`) directly into the active kernel.

### Option B — Manual Virtual Environment Setup

```bash
git clone https://github.com/TPOJL/PINN.git
cd PINN
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
jupyter lab Burgers_FDM_PINN_fixed.ipynb
```

> **Note:** `pyDOE` is intentionally pinned to `0.3.8` because `pyDOE 1.x` renamed the Python import package to `pydoe`, while the notebook imports `from pyDOE import lhs`.

---

## Loading a Saved Checkpoint

```python
import torch

ckpt = torch.load("results/<checkpoint_file>.pth", map_location="cpu", weights_only=True)
model = u_NN(ckpt["layers_list"], ckpt["lb"], ckpt["ub"], nu=ckpt["viscosity"])
model.load_state_dict(ckpt["state_dict"])
model.to(device).eval()
```

---

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2017). *Physics-Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations*. [arXiv:1711.10561](https://arxiv.org/abs/1711.10561)
- Original tutorial: Adarsh Gouda, *Solving 1D Burgers' Equation — Finite Difference vs Neural Network*, [adarshgouda.github.io](https://adarshgouda.github.io/html_pages/Burgers_FDM_PINN.html)
