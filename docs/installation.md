# Installation

Choose a Python version that your backend supports, starting with Python 3.10.
The first waveform runs on CPU with either PyTorch or JAX. It needs no
external data, Lean or `reference` extra.

## Install from PyPI

Create a virtual environment. On macOS or Linux, run

```sh
python -m venv .venv
. .venv/bin/activate
```

In PowerShell, run `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
Choose **one** command. The minimum version allows pip to install the
[public release candidate](https://pypi.org/project/diffgw/0.1.0rc2/)
or a newer version. Use `==0.1.0rc2` to reproduce RC2 exactly.

| Backend | Command |
| --- | --- |
| PyTorch | `python -m pip install "diffgw[torch]>=0.1.0rc2"` |
| JAX | `python -m pip install "diffgw[jax]>=0.1.0rc2"` |
| Both | `python -m pip install "diffgw[torch,jax]>=0.1.0rc2"` |
| JAX with NumPyro for sampling | `python -m pip install "diffgw[pe-jax]>=0.1.0rc2"` |
| Scalar reference only | `python -m pip install "diffgw[reference]>=0.1.0rc2"` |

Run the [first waveform](tutorials/01_quickstart_and_parity.md) or
[check a reference derivative](lean.md#evaluate-a-packaged-derivative).
The [compatibility matrix](releases/0.1.0.md#compatibility-and-checks)
explains which extras each check uses.

## Get the tutorial scripts

The Python examples are separate from the wheel. To use the published
RC2 scripts with your installed package, download and unpack the
[versioned repository archive](https://github.com/xangma/diffgw/archive/refs/tags/v0.1.0rc2.zip)
and run the commands from the directory containing `examples/`.
Starting with 0.1.0, the [source archive](https://pypi.org/project/diffgw/#files)
also includes all four scripts. You can keep the wheel installed.

## Install from source

For the development version, clone the repository.

```sh
git clone https://github.com/xangma/diffgw.git
cd diffgw
```

To use a published source distribution instead, download the matching
`.tar.gz` from [PyPI](https://pypi.org/project/diffgw/#files). For example,
to unpack [RC2](https://pypi.org/project/diffgw/0.1.0rc2/#files), run

```sh
tar -xzf diffgw-0.1.0rc2.tar.gz
cd diffgw-0.1.0rc2
```

From the chosen source directory, create a virtual environment. On macOS or
Linux, run

```sh
python -m venv .venv
. .venv/bin/activate
```

In PowerShell, run `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.
Choose **one** editable install. Editable installs pick up changes to the
Python source files in this directory.

| Backend | Command |
| --- | --- |
| PyTorch | `python -m pip install -e ".[torch]"` |
| JAX | `python -m pip install -e ".[jax]"` |
| Both, for comparing results | `python -m pip install -e ".[torch,jax]"` |
| JAX with NumPyro for [sampling](guides/parameter-estimation.md) | `python -m pip install -e ".[pe-jax]"` |
| Scalar reference only | `python -m pip install -e ".[reference]"` |

Continue to the [first waveform](tutorials/01_quickstart_and_parity.md) or
[check a reference derivative](lean.md#evaluate-a-packaged-derivative).

The `all` extra installs both tensor backends and analysis tools. Add
`reference`, `dev` or `docs` separately for scalar comparisons, development
or documentation. The Lean toolchain is always a separate installation.

For the [SEOBNRv4 reduced-order model](external-data.md), add `rom-official`
to the chosen backend. The 0.1.0 source supports `.[jax,rom-official]`.
RC2 also needs `torch` for dataset lookup.

## Install a local wheel

Download the wheel from [PyPI](https://pypi.org/project/diffgw/#files).
These examples use `diffgw-0.1.0rc2-py3-none-any.whl`. For a different
release, replace `0.1.0rc2` in every filename and version argument below.
Choose one of the installations below. Each creates a clean environment
so you can check a single extra in isolation. These commands
use a macOS or Linux shell.

### PyTorch

```sh
python -m venv .venv-torch
. .venv-torch/bin/activate
python -m pip install "./diffgw-0.1.0rc2-py3-none-any.whl[torch]"
```

### JAX

```sh
python -m venv .venv-jax
. .venv-jax/bin/activate
python -m pip install "./diffgw-0.1.0rc2-py3-none-any.whl[jax]"
```

Use either backend for the [quickstart](tutorials/01_quickstart_and_parity.md).
Run `deactivate` before creating another environment.

### Reference only

Use this option to [evaluate a packaged derivative](lean.md#evaluate-a-packaged-derivative)
without installing either tensor backend.

```sh
python -m venv .venv-reference
. .venv-reference/bin/activate
python -m pip install "./diffgw-0.1.0rc2-py3-none-any.whl[reference]"
```

## Testing a local release candidate

For an optional installation check, place the matching source archive beside
the wheel and unpack it with `tar -xzf diffgw-0.1.0rc2.tar.gz`. Stay in the
directory **containing** the unpacked folder. Run the command matching your
active environment.

=== "PyTorch only"

    ```sh
    python -I diffgw-0.1.0rc2/scripts/check_installed_backend.py torch --version 0.1.0rc2
    ```

=== "JAX only"

    ```sh
    python -I diffgw-0.1.0rc2/scripts/check_installed_backend.py jax --version 0.1.0rc2
    ```

=== "Reference only"

    ```sh
    python -I diffgw-0.1.0rc2/scripts/check_installed_backend.py reference --version 0.1.0rc2
    ```

The backend checks cover the installed version, continuous-wave and Kerr
ringdown outputs and source-parameter gradients. The reference check
compares the catalog with the Lean definitions and evaluates a TaylorF2
distance derivative. Each check rejects an unexpected tensor backend.
The `-I` flag isolates the installed package from local Python paths.

## Optional Lean verification

The wheel includes the exported expressions. For the Python numerical checks
from a Git checkout, install both backends and the reference and test tools.

```sh
python -m pip install -e ".[torch,jax,reference,dev]"
python -m scripts.run_math_reference_ci
```

To rebuild the expressions or check the proofs, follow the [Lean setup and
commands](lean.md) in a checkout or unpacked source archive. The
[mathematical reference](math/index.md#reproduce-the-cpu-qualification)
describes the numerical tests and their scope.
