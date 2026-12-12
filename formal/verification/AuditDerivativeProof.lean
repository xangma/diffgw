import GeneratorProof
import DirectionalProof
import WaveformDerivativeProof
import Lean.Elab.Command
import Lean.Util.CollectAxioms

/- Check the dependencies recorded by Lean for the generator and its Taylor applications. -/
run_cmd do
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  for name in #[``GeneratorProof.derivative_sound, ``DirectionalProof.hasDerivAt_value,
                ``DirectionalProof.packed_sound, ``DirectionalProof.taylorCarrier_sound,
                ``WaveformDerivativeProof.taylorAmplitude_frequency, ``WaveformDerivativeProof.typedAmplitude_frequency] do
    let axioms ← Lean.collectAxioms name
    let unexpected := axioms.filter (!allowed.contains ·)
    unless unexpected.isEmpty do
      throwError "unexpected axioms in {name}: {unexpected}"
