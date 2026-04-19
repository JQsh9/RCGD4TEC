# RCGD4TEC

**R**iemannian **C**onjugate **G**radient **D**escent for **T**otal **E**lectron **C**ontent map completion.

This repository implements the Riemannian conjugate gradient descent (RCGD) algorithm for fixed tubal-rank third-order tensor completion, and applies it to filling in missing pixels in Total Electron Content (TEC) maps from the VISTA database.

## Background

Ground-based Global Navigation Satellite System (GNSS) TEC maps are a primary data source for studying the ionosphere, but the raw maps have substantial missingness because receiver stations are unevenly distributed. Representing a sequence of TEC maps as a third-order tensor (latitude × longitude × time) lets us frame the gap-filling problem as **low-tubal-rank tensor completion**.

The solver implemented here follows Song, Wang, and Ng (2023), which views the set of third-order tensors with fixed transformed multi-rank as a smooth manifold and applies conjugate gradient descent with retraction. The tensor operations it needs (t-product, t-SVD, t-QR, conjugate transpose) are the DFT-based definitions of Kilmer, Braman, Hao, and Hoover (2013).

## Repository structure

```
RCGD4TEC/
├── tensor_toolbox/              # Third-order tensor algebra (Kilmer et al., 2013)
│   ├── __init__.py
│   ├── t_prod.py                # t-product
│   ├── conjugate_transpose.py   # tensor conjugate transpose
│   ├── t_svd.py                 # t-SVD (skinny and truncated)
│   ├── t_qr.py                  # t-QR decomposition
│   └── t_eye.py                 # identity tensor
├── rcgd/                        # RCGD solver (Song, Wang, Ng, 2023)
│   ├── __init__.py
│   ├── rcgd.py                  # main solver + `run(...)` wrapper
│   ├── project_Tl.py            # projection onto the tangent space
│   ├── ROmega.py                # restriction to the observed index set
│   └── update.py                # retraction / SVD-based update step
├── demo.ipynb                   # end-to-end example on VISTA TEC data
├── requirements.txt
├── .gitignore
└── README.md
```

`rcgd/` depends on `tensor_toolbox/` (e.g. `from tensor_toolbox import t_prod`). As long as Python is launched from the repo root (or the repo root is on `sys.path`), imports resolve automatically — the demo notebook handles this in its first cell.

## Installation

```bash
git clone https://github.com/<your-username>/RCGD4TEC.git
cd RCGD4TEC
pip install -r requirements.txt
```

## Data

The demo uses the **VISTA TEC Database (v2.0)**, which is **not** included in this repository. Download it directly from Deep Blue Data:

> Sun, H., Ren, J., Chen, Y., Zou, S., Chang, Y., Wang, Z., & Coster, A. (2023). *VISTA TEC Database (ver 2.0)* [Data set]. University of Michigan – Deep Blue Data. <https://doi.org/10.7302/jab6-2911>

The demo notebook expects a `.mat` file at `../data/170902_VISTA.mat` (i.e. a `data/` folder sitting next to `RCGD4TEC/`). Adjust the path in the notebook if you place the data elsewhere.

## Quick usage

```python
import numpy as np
from rcgd import run

# X is a 3-D tensor with np.nan on missing entries
mask = ~np.isnan(X)                       # True where observed
result = run(X, mask, rank=4)             # rank = target tubal rank
X_hat = result["X_hat"]                   # completed tensor
print(result["train_rmse"], result["time"])
```

See `demo.ipynb` for a full walk-through on VISTA TEC maps, including random-dropout simulation, reconstruction, and side-by-side visualization.

## References

If you use this code, please cite the two underlying papers and the dataset:

- Song, G. J., Wang, X. Z., & Ng, M. K. (2023). Riemannian conjugate gradient descent method for fixed multi-rank third-order tensor completion. *Journal of Computational and Applied Mathematics*, 421, 114866. <https://doi.org/10.1016/j.cam.2022.114866>
- Kilmer, M. E., Braman, K., Hao, N., & Hoover, R. C. (2013). Third-order tensors as operators on matrices: A theoretical and computational framework with applications in imaging. *SIAM Journal on Matrix Analysis and Applications*, 34(1), 148–172. <https://doi.org/10.1137/110837711>
- Sun, H., Ren, J., Chen, Y., Zou, S., Chang, Y., Wang, Z., & Coster, A. (2023). VISTA TEC Database (ver 2.0) [Data set]. University of Michigan – Deep Blue Data. <https://doi.org/10.7302/jab6-2911>
