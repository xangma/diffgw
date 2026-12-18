# Waveform specification template

Copy this outline for each waveform model, component, and extension
specification. Replace guidance with specific facts and retain the six
level-two headings in order. Add level-three headings as needed. The canonical
model page links to component pages instead of repeating their derivations.

For a public cataloged model, set `WaveformDefinition.spec_page` to the new
`math/<model>.md` path and leave the two markers below. Run
`python scripts/generate_waveform_library_table.py` to fill in the identity,
scope, supported backends, and option availability from the catalog. A research
specification outside the catalog may use this outline with a manually stated
status and blocker table. Its presence does not make it a public waveform.
Remove the generated markers for standalone component or extension pages and
give their stable ID and version in **Scope and status**.

<!-- BEGIN GENERATED WAVEFORM DEFINITION -->

The generator replaces this sentence for a registered model.

<!-- END GENERATED WAVEFORM DEFINITION -->

## Scope and status

Identify the model, variant, domain, modes and physical parameter range.
State what is implemented, conditional or pending. When mathematical meaning
changes, explain the difference from the previous version and identify the
affected component IDs.
Distinguish the mathematical generator, any trained or interpolated surrogate,
and wrappers around external data. Give each a separate status. Link to the
public generation guide only if the specified variant is actually dispatched.

## Inputs, conventions, and options

Record public and reference inputs, units, domains, defaults, frequency or time
grid, Fourier sign, polarization and mode convention, phase and time origin,
frame, cutoffs, and derivative behavior at branch boundaries. Explain which
option choices run in Torch/JAX and which exist only in the scalar reference.
Name every required numerical table, interpolation rule, calibration file, or
trained asset with its version, hash, availability, and terms.

## Mathematics and components

Write the composition equation and link separately versioned component pages.
Pin each primary source to a revision and an equation, table or algorithm.
Show how its notation and units lead to the Lean definition. Explain any
additional project conventions. Use `pending` when an equation
or algorithm is unresolved, `conditional` when evaluation needs declared
external inputs, `executable` when the stated reference can run, and
`diagnostic` for checks that are not production mathematics. These statuses
describe implementation state.

| Component ID/version | Source equation or algorithm | Variant | Status | Lean declaration | Scalar reference | Torch | JAX | Maintained check or blocker |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Stable ID and version | Paper or asset location | Paper, carrier, or project adapter | Implementation state | Link or pending | Function or pending | Function or pending | Function or pending | Test or unresolved gate |

For a time-domain generator, include initial conditions, ODE right-hand side,
integration and event rules, numerical convergence, and any time-to-frequency
transform. For a reduced-order model, specify the training set, basis,
interpolation, error measure, asset provenance, and independent holdouts.

## Implementation mapping

Link each registered component to its [Lean declaration](lean-proofs.md),
exported expressions or fixtures, scalar evaluator and native Torch and JAX
functions. Identify which inputs the implementations share. State where
the paper's form differs from the carrier,
including signs, normalizations, branches, interpolation, and additional fit
digits. Say explicitly when a frontend or option is absent. The native
evaluator must not call the scalar reference, and a reference-only expression
must not appear as a native option in the catalog.

## Evidence and limitations

For each exact result link the theorem, state its assumptions and identify
excluded branches or boundaries. Describe sampled value and derivative checks
separately from proofs, external comparisons and physical validation.
For each claimed result give component IDs, variants,
inputs and parameter range, precision/device, metrics, thresholds, failures,
and reproducible evidence. List unresolved gates and qualification blockers.

## Reproduce the checks

Give the focused commands for this model, required dependencies, optional
assets and the relevant CI gate. Link to the [CPU checks](index.md#reproduce-the-cpu-qualification)
for replay without Lean and the [Lean checks](lean-proofs.md#reproduce-the-checks)
for regeneration and proof audits. Identify the files to review after
updating a source, equation, convention or asset.
