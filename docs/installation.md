# Installation

Install DiffGW in editable mode with the frontend and optional tools you need:

```bash
git clone https://github.com/xangma/diffgw.git
cd diffgw

# PyTorch only
pip install -e ".[torch]"

# JAX only
pip install -e ".[jax]"

# All backends, inference tools, and documentation dependencies
pip install -e ".[all,dev,docs]"
```

You can generate waveforms, take derivatives and use the packaged reference expressions without installing Lean.

Optional ROM datasets are acquired separately; see [External Datasets](external-data.md).
After installation, continue with the [quickstart tutorial](tutorials/01_quickstart_and_parity.md).

## Optional Lean verification

Install `elan`, the Lean toolchain manager, once. On macOS with Homebrew, run
`brew install elan-init`. On Ubuntu, run `sudo apt install elan`.
[Homebrew package](https://formulae.brew.sh/formula/elan-init) · [elan installation instructions](https://github.com/leanprover/elan#installation)

From the repository root, install the version of Lean pinned by this checkout.
Then rebuild the waveform definitions and compare them with the packaged export.
This check uses only Lean and Python's standard library.

```sh
elan toolchain install "$(cat formal/lean-toolchain)"
python -S scripts/check_waveform_authority.py
```

To verify the derivative generator and the [waveform derivative proofs](math/lean-proofs.md#derivatives-of-exported-expressions)
with mathlib, run this from a checkout or unpacked source distribution. Lake fetches the pinned dependencies
and compiles the axiom audit. This command uses Python's standard library.

```sh
python -S -m scripts.check_derivative_proof
```

To check the waveform-specific theorems and compare their statements with the
packaged theorem index, install the Python reference dependencies.

```sh
python -m pip install -e '.[reference]'
python -m scripts.check_waveform_lean
```

To run the full CPU check used by CI, install both backends and the test
dependencies. This command rebuilds the expected test values, checks the proofs
and compares the PyTorch and JAX outputs with the Lean definitions.

```sh
python -m pip install -e '.[reference,torch,jax,dev]'
python -m scripts.run_math_reference_ci --with-lean
```

For commands to inspect a proof group or check one waveform family, see the
[proof guide](math/lean-proofs.md#reproduce-the-checks).
