# COMEGS

COMEGS is a Python library for comet dynamics and orbit modeling. It provides
utilities for configuring dynamical simulations, handling observation data,
and modeling cometary non-gravitational accelerations with TudatPy.

The code includes Marsden-type, multi-species, piecewise, and thermophysical
acceleration models.

> **Development status:** COMEGS is under active development. Its API may
> change between releases.

## Requirements

- Python 3.10 or later
- TudatPy installed in the Python environment where you will use COMEGS

TudatPy is distributed through Conda. If it is not already installed in your
environment, install it by following the
[TudatPy installation guide](https://docs.tudat.space/en/latest/getting-started/installation.html).

You can use an existing Conda environment that contains TudatPy. You do not
need to create a separate environment for COMEGS.

## Installation

Install COMEGS into the same Python environment where TudatPy is installed.
You do not need to create a separate environment for COMEGS. Follow the
[TudatPy installation guide](https://docs.tudat.space/en/latest/getting-started/installation.html)
to install TudatPy if your chosen environment does not have it yet.

After COMEGS is published to PyPI, install it with:

```bash
conda activate <your-existing-tudat-environment>
python -m pip install comegs
```

Until it is published, install it from a local checkout:

```bash
python -m pip install .
```
