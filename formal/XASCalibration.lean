import XASAmpCalibration
import XASPhaseCalibration
import XASSurfaces

/-! Instantiate the v1 carrier directly from an external table of empirical
expressions. The second entry point accepts their evaluations so numerical
tests can replay the pinned samples without distributing the author's rows. -/
namespace XASAuthority
open PhenomDAuthority

variable {A : Type} [Scalar A]

def ampInputs (l : Landmarks A) (p : Samples A) : AmpInputs A :=
  ⟨l.meco,l.isco,l.rd,l.damp,p .rd_amp_gamma3,p .rd_amp_gamma2,p .rd_amp_v1,p .int_amp_va,
   fun i => #v[p .ins_amp_r2,p .ins_amp_r3,p .ins_amp_r4][i.val]⟩

def calibrate (s : Source A) (p : Samples A) : Fits A :=
  let l := landmarks p
  let amp := ampCalibration s (ampInputs l p)
  let ph := phaseCalibration s.coords l p
  fun k => match k with
    | .ampLeft | .ampRight | .width | .lam | .ringHeight | .rho _ | .quartic _ => amp k
    | _ => ph k

def calibratedWaveform (rows : SurfaceTable) (s : Source A) (o : Observer A) :=
  waveform s (calibrate s (surfaces rows s)) o

def calibratedTangent (rows : SurfaceTable) (s : Source (Jet A)) (o : Observer (Jet A)) :=
  strainTangent (calibratedWaveform rows s o)

end XASAuthority
