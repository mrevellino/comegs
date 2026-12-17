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

Activate the environment where TudatPy is installed, then install COMEGS:

```bash
conda activate <your-existing-tudat-environment>
python -m pip install comegs