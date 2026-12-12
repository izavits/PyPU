# Installation

```bash
pip install pypu-learn
```

The package is imported as `pypu` and needs Python 3.11 or newer. (The PyPI name `pypu`
belongs to an unrelated project, hence `pypu-learn`.) It depends on NumPy, SciPy,
scikit-learn and LightGBM.

## Optional extras

Some models need a library that is not installed by default:

| Extra | Installs | Needed by |
| --- | --- | --- |
| `xgboost` | XGBoost | {class}`~pypu.models.UPUBoost`, {class}`~pypu.models.NNPUBoost`, {class}`~pypu.models.ImbalancedNNPUBoost` |
| `torch` | PyTorch, jenkspy | {class}`~pypu.models.LBE`, {class}`~pypu.models.PUe`, {class}`~pypu.models.ALMPU`, {class}`~pypu.models.ImPULSeS`, {class}`~pypu.models.PSPU`, {class}`~pypu.models.WConPU` |
| `cvxopt` | CVXOPT | {class}`~pypu.prior.KMPrior`, and {class}`~pypu.models.PUe` when no prior is given |
| `pyod` | PyOD, PyTorch | {class}`~pypu.models.IFPNU` with `detector="DIF"`, PyOD's deep isolation forest |

```bash
pip install "pypu-learn[xgboost]"
pip install "pypu-learn[torch]"
pip install "pypu-learn[cvxopt]"
pip install "pypu-learn[pyod]"
pip install "pypu-learn[xgboost,torch,cvxopt,pyod]"  # all of them
```

A model or detector whose extra is missing raises an `ImportError` that names the extra to
install. Any other PyOD detector can be passed to {class}`~pypu.models.IFPNU` once PyOD is
installed, with the `pyod` extra or on its own.

[CVXOPT](https://cvxopt.org) is licensed under the GPL-3.0; PyPU itself stays under the BSD
3-Clause License.

The [examples](auto_examples/index.rst) also need matplotlib: `pip install matplotlib`.

## Platform notes

**macOS.** The LightGBM-based models need the OpenMP runtime, which LightGBM's wheels do
not include:

```bash
brew install libomp
```

PyTorch bundles its own OpenMP runtime, which conflicts with the one LightGBM uses. PyPU
loads LightGBM first and runs its PyTorch models, and the PyTorch detectors of
{class}`~pypu.models.IFPNU` such as DIF, on one thread, so they work together, but
importing `torch` yourself before using a LightGBM-based model can crash LightGBM.

For the same reason, call a fitted model's network yourself, such as the encoder of
{class}`~pypu.models.ImPULSeS` (`encoder_`) or the network of
{class}`~pypu.models.WConPU` (`network_`), only on one thread:

```python
import torch

torch.set_num_threads(1)
with torch.no_grad():
    embeddings = clf.encoder_(torch.from_numpy(X).float()).numpy()
```

Their layers of 256 units otherwise run on several threads, which crashes next to
LightGBM's runtime. `copy.deepcopy` of a fitted model is safe: PyPU copies its networks on
one thread.

**Linux.** PyPI's PyTorch wheels include CUDA. For the smaller CPU build, install PyTorch
first as described on [pytorch.org](https://pytorch.org), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "pypu-learn[torch]"
```

## Development version

To try features that are not released yet, install from GitHub:

```bash
pip install git+https://github.com/izavits/PyPU.git
```

To work on PyPU itself, see [Contributing](contributing.md).
