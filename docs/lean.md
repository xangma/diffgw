# Run the Lean checks

**Lean is optional.** The wheel includes the exported mathematical expressions.
Install a tensor backend to generate waveforms, or the `reference` extra to
inspect the high-precision scalar calculations. Only rebuilding the definitions
or checking the proofs requires the Lean toolchain.

| Goal | Where to run it | What you need |
| --- | --- | --- |
| [Evaluate a packaged derivative](#evaluate-a-packaged-derivative) | Installed wheel or source | Python and `[reference]` |
| [Check the exported definitions](#check-the-exported-definitions) | Checkout or unpacked source archive | Python standard library and Lean |
| [Verify the theorems](#verify-the-theorems) | Checkout or unpacked source archive | Lean and `[reference]` for the family checks, Lake and mathlib for the derivative proofs |
| [Compare both frontends](#compare-both-frontends) | Git checkout with the test suite | Both backends, `[reference,dev]` and optionally Lean |

## Evaluate a packaged derivative

From a source directory, run `python -m pip install -e '.[reference]'` in
your virtual environment. For a wheel, use the
[reference-only installation](installation.md#reference-only). This example
checks the inverse-distance law for the plus polarization of TaylorF2.
The mass and distance below are expressed in seconds and the frequency in Hz.

```python
from mpmath import mp
from diffgw_reference.taylor_gradients import waveform

with mp.workdps(70):
    values, jac = waveform(
        dict(M_sec="0.0003", D_sec=100, eta="0.24", f=45),
        axes=("D_sec",), dps=70,
    )
    h = values["h_plus"]
    assert h and mp.almosteq(jac["h_plus"]["D_sec"], -h / 100)
    print(mp.nstr(jac["h_plus"]["D_sec"], 12))
```

The evaluator runs arithmetic exported by Lean. SymPy is included in the
reference extra for separate symbolic comparisons. This derivative uses
mpmath for numerical evaluation.

## Check the exported definitions

Start at the root of a checkout or unpack the matching source distribution.
The wheel alone does not contain the Lean project. Install
[elan](https://github.com/leanprover/elan#installation) once. On macOS use
`brew install elan-init`, or on Ubuntu use `sudo apt install elan`.
Then select the project's pinned toolchain.

```sh
elan toolchain install "$(cat formal/lean-toolchain)"
python -S scripts/check_waveform_authority.py
```

The checker builds the Lean library in a temporary directory and compares
the exported definitions with the packaged copy. For 0.1.0 and both release
candidates, expect 171 distinct component IDs across 14 waveform
specifications. A component can appear in several specifications.
This check verifies the ID mapping and the contents of the export.
The `-S` flag keeps third-party Python packages out of this check.

## Verify the theorems

With the `reference` extra installed, the first command checks the family
theorems, audits their axioms and compares the results with the packaged
index. It also checks three TaylorF2 relations at first post-Newtonian
order (1PN). The second command prints the Lean input for one family so
you can inspect the assumptions. These checks use SymPy to translate
scalar reference expressions into Lean.

```sh
python -m scripts.check_waveform_lean
python -m scripts.check_waveform_lean --show-source taylorf2
```

For the derivative proofs and axiom audit, run the following separately.
The first run downloads the pinned mathlib dependencies and can take longer.
This command uses the Python standard library.

```sh
python -S -m scripts.check_derivative_proof
```

Read the [theorem catalog](math/lean-proofs.md#catalog-by-waveform) for the
component IDs, domains and assumptions. The [derivative proof guide](math/lean-proofs.md#derivatives-of-exported-expressions)
explains the treatment of smooth branches, fitted inputs and joins.
The proofs concern the stated mathematical relations. Floating-point
agreement requires numerical checks, and [physical accuracy](validation.md#waveform-agreement-and-physical-validation)
requires independent observations or simulations.

## Compare both frontends

Use a Git checkout. The full numerical suite checks PyTorch and JAX against
the packaged reference data. The first invocation below needs no Lean installation.

```sh
python -m pip install -e '.[reference,torch,jax,dev]'
python -m scripts.run_math_reference_ci
```

To also regenerate expected values and check the proofs, use this command
in place of the last line.

```sh
python -m scripts.run_math_reference_ci --with-lean
```

For per-job commands, GPU requirements and CI selection, see
[reproducing the reference checks](math/index.md#reproduce-the-cpu-qualification).
