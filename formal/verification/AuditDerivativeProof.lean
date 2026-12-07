import WaveformDerivativeProof
import Lean.Elab.Command
import Lean.Util.CollectAxioms

/- Check the dependencies recorded by Lean for the actual compiled theorem. -/
run_cmd do
  let name := ``WaveformDerivativeProof.taylorAmplitude_frequency
  let axioms ← Lean.collectAxioms name
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let unexpected := axioms.filter (!allowed.contains ·)
  unless unexpected.isEmpty do
    throwError "unexpected axioms in {name}: {unexpected}"
