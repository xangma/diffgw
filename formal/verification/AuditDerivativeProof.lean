import TaylorStrainProof
import PhenomProjectionProof
import Lean.Elab.Command
import Lean.Util.CollectAxioms

/- Check the dependencies recorded by Lean for the generator and the physical waveform derivatives. -/
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[
    ``GeneratorProof.derivative_sound, ``DirectionalProof.hasDerivAt_value,
    ``DirectionalProof.packed_sound, ``DirectionalProof.taylorCarrier_sound,
    ``WaveformDerivativeProof.taylorAmplitude_frequency, ``WaveformDerivativeProof.typedAmplitude_frequency,
    ``TaylorPhaseProof.coefficients_export, ``TaylorPhaseProof.phase_frequency,
    ``TaylorProjectionProof.project_sound, ``TaylorStrainProof.strain_frequency,
    ``PhenomProjectionProof.phaseAdapter_none_hasDerivAt,
    ``PhenomProjectionProof.phaseAdapter_ref_hasDerivAt,
    ``PhenomProjectionProof.polarizations_hasDerivAt
  ] do
    let axioms ← Lean.collectAxioms name
    let unexpected := axioms.filter (!allowed.contains ·)
    unless unexpected.isEmpty do
      throwError "unexpected axioms in {name}: {unexpected}"
