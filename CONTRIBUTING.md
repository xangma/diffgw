# Contributing to diffGW

Use the [development setup](#setting-up-the-environment) for code, tests or
documentation. For a new waveform or a change to its equations, follow the
[versioned waveform workflow](#adding-or-changing-a-versioned-waveform).
Both the PyTorch (`torchwave`) and JAX (`jaxwave`) frontends use the
backend-independent `diffgw_core` package.

---

## 1. Code of Conduct & Community Tone

diffgw is an open scientific project committed to providing a welcoming, professional, and harassment-free environment for everyone.

### Our Values
- **Respect & Inclusivity**: Treat all contributors, maintainers, and users with respect, regardless of background, identity, or experience level.
- **Scientific Rigor & Constructive Discourse**: Critique ideas, mathematics, and implementations constructively. Frame discussions around evidence, peer-reviewed literature, and empirical benchmark results.
- **Collaboration & Mentorship**: Support newcomers, provide clear feedback during code reviews, and foster open scientific collaboration.

Unacceptable behavior—including harassment, insults, exclusionary language, or unprofessional conduct—will not be tolerated in issues, pull requests, or project forums.

---

## 2. Licensing & Implementation Guidelines

diffgw is released under the permissive **MIT License**. To ensure diffgw remains independent, lightweight, and strictly MIT-licensed, contributions must follow these guidelines:

1. **Literature-First Derivations**:
   - All physics models, waveform phasing expressions, ringdown fits, and coordinate transformations should be derived directly from primary **peer-reviewed literature**, public technical reports, or independent first-principles derivations.
2. **Original Implementations**:
   - diffgw is an independent, native Python/PyTorch/JAX framework. Contributions must not copy or adapt copyleft/GPL implementation code. Permissively licensed adaptations require explicit source, version, license, and attribution records.
   - Standard reference tools are welcome as external benchmarks and validation oracles for unit test tolerances.
3. **Citation & Provenance Documentation**:
   - Every new approximant or calibration must cite its foundational paper in [`CITATIONS.md`](CITATIONS.md).
   - Document derivations, coefficient sources, and sign conventions in [`docs/provenance_ledger.md`](docs/provenance_ledger.md) and [`docs/comparison.md`](docs/comparison.md#model-specific-differences-from-lal).
4. **Third-Party Data & Calibration Assets**:
   - External calibration datasets (such as Numerical Relativity waveforms or public surrogate meshes) must have documented license terms compatible with distribution or external download.
   - Record all dataset attributions in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## 3. Cross-Framework FP64 Parity Requirement

### Prototype and release boundary

Unvalidated waveform models, physics components, surrogate tables, and training experiments
belong on a development or feature branch until their declared scientific gates
pass. Keep research under `dev/` on that branch; do not merge it into `main`,
register public aliases, export it from `src/`, or include it in distributions.
Tested mathematical components may land separately with their bounded claims.

Before promoting a native ROM, qualify its source generator, held-out compression
and interpolation errors, both runtime frontends, and parameter derivatives over
a declared domain. Record source and data hashes, numerical settings, independent
references, thresholds and failures. Finite output and backend agreement alone
do not validate the physics. Packaging tests enforce the development boundary.

Contributions should maintain numerical consistency between PyTorch (`torchwave`) and JAX (`jaxwave`). The standards below are development targets; current coverage and model-specific exceptions are recorded in the [validation guide](docs/validation.md).

### Parity Standards
- **Co-Equal Implementations**: Any new waveform approximant, detector projection, or inference tool must be implemented in **both** `torchwave` (PyTorch) and `jaxwave` (JAX), sharing common analytical physics constants and coefficient tables via `diffgw_core`.
- **FP64 Precision**: Reference checks must use double precision (`torch.float64` in PyTorch, `jax.config.update("jax_enable_x64", True)` in JAX).
- **Mathematical Agreement**:
  - Target the following cross-frontend tolerances, documenting any justified model-specific exceptions and metric definitions:
    $$\text{Relative } L_2 \text{ error} \le 10^{-11}, \quad \text{Mismatch } 1 - \mathcal{O}(h_{\text{torch}}, h_{\text{jax}}) \le 10^{-14}$$
  - Parity tests must cover polarizations ($h_+$, $h_\times$), individual multipoles $(\ell, m)$, phase derivatives, and edge parameter regimes (e.g., extreme mass ratios, near-extremal spins).
- **Mandatory Parity Tests**: Add a dedicated parity test under `tests/parity/test_<model>_parity.py` for each new model or modification.

---

## 4. Development Instructions

### Setting Up the Environment

1. Clone the repository.
   ```bash
   git clone https://github.com/xangma/diffgw.git
   cd diffgw
   ```

2. Create and activate a Python 3.10+ virtual environment.
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. For both frontends, inference tools, scalar references and tests, run

   ```sh
   python -m pip install -e '.[all,reference,dev]'
   ```

   The `all` extra includes both backends, NumPyro and HDF5 support.
   The `reference` extra adds SymPy and mpmath. For work on a single
   backend, use `.[torch,dev]` or `.[jax,dev]` and select tests for it.

To check documentation changes, run these commands from the checkout.

```sh
python -m pip install -e '.[docs]'
python scripts/generate_waveform_library_table.py --check
python scripts/generate_waveform_coverage.py --check
python -m mkdocs build --strict
```

### Adding or Changing a Versioned Waveform

1. Start with the [specification template](docs/math/waveform-spec-template.md).
   Pin the paper revision, equation numbers and calibration inputs. Explain
   changes of variables, conventions and branch choices. Bump the specification
   version when the mathematics changes. Reuse unchanged component IDs.
2. Derive the equations in `formal/` directly from those sources. Match the
   top-level Lean namespace to the file name so the exporter can locate it.
   Pair each component ID with its declaration in the family's `components` list.
   Include the list in [WaveformAuthority.components](formal/WaveformAuthority.lean)
   and register the model and its `spec_page` in the
   [catalog](src/diffgw_core/waveform_definitions/catalog.py). Add new Lean
   modules to the corresponding `lakefile.toml`.
3. Implement the scalar reference in [diffgw_reference](src/diffgw_reference)
   and the tensor operations in both native frontends. Match `SPEC_VERSION`
   and `COMPONENT_IDS` to the catalog, and bind new native classes via
   `definition_id`. Keep the scalar reference independent of production
   helpers. Update the [coverage inventory](docs/waveforms/coverage.json),
   any public exports and dispatch names, the [catalog tests](tests/test_waveform_definitions.py)
   and the [documentation navigation](mkdocs.yml).
4. Add a source-derived relation to a proof group in
   [check_waveform_lean.py](scripts/check_waveform_lean.py). Record the component
   IDs, assumptions and scope. For a derivative theorem in `formal/verification/`,
   import its module and list the theorem in the
   [axiom audit](formal/verification/AuditDerivativeProof.lean).
5. Export the expressions and derivatives needed by tests through
   `WaveformAuthority.exportJson`. For numerical fixtures, register the Lean
   generator in [check_lean_test_vectors.py](scripts/check_lean_test_vectors.py).
   Generate the numerical vectors without SymPy, Torch or JAX. The
   [family theorem checks](docs/math/lean-proofs.md#what-the-checks-establish)
   can use SymPy to translate scalar expressions for Lean to check against
   independent relations. Identify shared constants, tables and fitted inputs.
   Check both native implementations at ordinary points and on each
   side of joins and cutoffs. Include the tests in the
   [reference inventory](tests/math_reference_files.txt).

With the [reference dependencies](docs/math/index.md#reproduce-the-cpu-qualification)
and [pinned Lean toolchain](docs/installation.md#optional-lean-verification)
installed, run the relevant generators from the repository root. The first
three commands update the packaged definitions, theorem index and numerical
fixtures. The last two update the generated parts of the documentation.

```sh
python -S scripts/check_waveform_authority.py --write
python -m scripts.check_waveform_lean --write-index
PYTHONPATH=src python -S -m scripts.check_lean_test_vectors --write
python scripts/generate_waveform_library_table.py
python scripts/generate_waveform_coverage.py
```

Review the generated diff against the sources, then run
`python -m scripts.run_math_reference_ci --with-lean` for the numerical checks,
regeneration and proof audits. The [verification guide](docs/math/lean-proofs.md#reproduce-the-checks)
also gives focused commands. Users can replay the checked-in examples without
installing Lean.

### Running Tests

| Goal | Command |
| --- | --- |
| Check the catalog and dispatch examples | `python -m pytest -q -ra tests/test_waveform_definitions.py tests/test_waveform_coverage.py` |
| Compare both frontends on one model | `python -m pytest -v tests/parity/test_phenomd_parity.py` |
| Run the parity suite | `python -m pytest -v tests/parity/` |
| Run the Python test suite | `python -m pytest -ra` |
| Require all CPU numerical reference tests to pass | `python -m scripts.run_math_reference_ci` |

Ordinary pytest runs can skip tests when optional dependencies, data or Lean
are missing. Use `-ra` to review skips and expected failures. For the CI
[CPU qualification](docs/math/index.md#reproduce-the-cpu-qualification)
with formal checks, install the pinned toolchain and run
`python -m scripts.run_math_reference_ci --with-lean`. The
[external binary checks](docs/comparison.md#reproducing-model-checks)
have their own installation and data requirements.

### Code Formatting and Linting

Use `ruff` to check code style and formatting.

- **Check formatting without modifying files**:
  ```bash
  ruff format --check src/ tests/
  ```

- **Automatically format code**:
  ```bash
  ruff format src/ tests/
  ```

- **Run linter**:
  ```bash
  ruff check src/ tests/
  ```

---

## 5. Pull Request Guidelines

Before submitting a pull request:
1. Ensure all existing and new tests pass (`pytest`).
2. Verify FP64 parity between PyTorch and JAX if adding or modifying physical models.
3. Ensure formatting conforms to project standards (`ruff format` and `ruff check`).
4. Update [`CITATIONS.md`](CITATIONS.md) and [`docs/provenance_ledger.md`](docs/provenance_ledger.md) with relevant academic references and mathematical derivations.
5. Provide a clear PR description explaining the scientific motivation, mathematical derivation, and verification benchmarks.


## 6. Documentation Evidence

Quantitative claims must link to committed measurements or a reproducible test and state their scope. A test threshold is an acceptance criterion, not a measured outcome. For each performance comparison, identify the baseline, source versions, model/options, parameter set, frequency/time grid, dtype, device, batch size, timing boundary, synchronization, repetitions, and uncertainty. Keep failed numerical checks visible and separate diagnostic timings from qualified results.

Distinguish interface availability, frontend consistency, external-reference agreement, derivative checks, and independent physical validation. Numerical tolerances are not exact equality or parameter-domain guarantees. Cite the method paper for the algorithm and a diffGW measurement for its performance. Use [validation evidence](docs/validation.md) and the [benchmark protocol](docs/benchmarking_protocol.md) when writing or updating claims.

## 7. Releasing a candidate

Follow the [release guide](RELEASING.md) to build the archives, exercise
each extra in isolation and verify a TestPyPI upload. The
[optional Lean checks](docs/lean.md) cover the packaged equations and
proofs separately.
