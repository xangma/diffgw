import TaylorStrainProof
import TaylorSpinStrainProof
import PhenomStrainProof
import PhenomParameterProof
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
    ``PhenomProjectionProof.polarizations_hasDerivAt,
    ``TaylorAmplitudeProof.amplitude_deriv,
    ``TaylorAmplitudeProof.amplitude_export,
    ``TaylorProjectionProof.project_varying,
    ``TaylorUnitsProof.mass_seconds_deriv,
    ``TaylorUnitsProof.distance_seconds_deriv,
    ``TaylorUnitsProof.delta_deriv,
    ``TaylorUnitsProof.eta_deriv,
    ``TaylorUnitsProof.conversions,
    ``TaylorUnitsProof.phase_sum_stage,
    ``TaylorParameterProof.pn_stage,
    ``TaylorParameterProof.speed_stage,
    ``TaylorParameterProof.intrinsic_stage,
    ``TaylorParameterProof.gauge_stage,
    ``TaylorParameterProof.BinaryPath.phase_parameters,
    ``TaylorParameterProof.BinaryPath.strain_parameters,
    ``TaylorSpinProof.raw_stage, ``TaylorSpinProof.row_stage,
    ``TaylorSpinProof.atFrequency_eq, ``TaylorSpinProof.strain_parameters,
    ``PhenomIntrinsicProof.amplitudeInspiral_frequency,
    ``PhenomIntrinsicProof.phasePN_frequency,
    ``PhenomIntrinsicProof.phaseInspiral_frequency,
    ``PhenomIntrinsicProof.phaseIntermediate_frequency,
    ``PhenomIntrinsicProof.phaseMR_frequency,
    ``PhenomIntrinsicProof.amplitudeMR_frequency,
    ``PhenomJoinProof.collocation_deriv,
    ``PhenomJoinProof.collocation_endpoints,
    ``PhenomJoinProof.phase_joins,
    ``PhenomJoinProof.amplitude_joins,
    ``PhenomFrequencyProof.phase_frequency,
    ``PhenomFrequencyProof.amplitude_frequency,
    ``PhenomStrainProof.waveform_frequency,
    ``PhenomSourceProof.coordinates_source, ``PhenomSourceProof.fitted_source,
    ``PhenomSourceProof.remnantQNM_source,
    ``PhenomNaturalProof.naturalCubic_source,
    ``PhenomEndpointProof.StableSpan.of_interior, ``PhenomEndpointProof.bSpline_source,
    ``PhenomCyclicProof.cyclicQNM_source,
    ``PhenomMixedProof.amplitudeInspiral_mixed, ``PhenomMixedProof.amplitudeMR_mixed,
    ``PhenomMixedProof.phaseInspiral_mixed, ``PhenomMixedProof.phaseIntermediate_mixed,
    ``PhenomMixedProof.phaseMR_mixed, ``PhenomPeakProof.peak_tracks,
    ``PhenomAssemblyProof.phase_source, ``PhenomAssemblyProof.amplitude_source,
    ``PhenomAssemblyProof.gauge_source,
    ``PhenomPhysicalProof.intrinsicDerivative_source,
    ``PhenomParameterProof.heldQNM, ``PhenomParameterProof.strain_parameters
  ] do
    let axioms ← Lean.collectAxioms name
    let unexpected := axioms.filter (!allowed.contains ·)
    unless unexpected.isEmpty do
      throwError "unexpected axioms in {name}: {unexpected}"
