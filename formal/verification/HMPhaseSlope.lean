import HMTransferJet

/-! The London phase transfer needs the response to a change of frequency
velocity with the source motion held fixed. This is an identity on jets.
Differentiability of the selected real branches is proved in HMPhaseProof. -/
namespace HMProof
open PhenomDAuthority PhenomMixedProof PhenomProjectionProof PhenomJetShift PhenomMovingJoin
open PhenomHMCarrier (Carrier carrierPhase ringCorrection attachedRing)
attribute [local instance] PhenomProjectionProof.realScalar
noncomputable section

namespace AffineSlope
variable {f g : J → J}

theorem fixed (a : J) : AffineSlope (fun _ => a) := by
  intro k
  refine ⟨0, fun u _ => ?_⟩
  simp

theorem input : AffineSlope (fun u => u) := by
  intro k
  refine ⟨1, fun u eq => ?_⟩
  exact jet_eq eq (by simp)

theorem add (hf : AffineSlope f) (hg : AffineSlope g) : AffineSlope (fun u => f u + g u) := by
  intro k
  obtain ⟨a,ha⟩ := hf k
  obtain ⟨b,hb⟩ := hg k
  refine ⟨a + b, fun u eq => ?_⟩
  simp only [ha u eq, hb u eq]
  apply jet_eq
  · rfl
  simp only [sa]
  ring

theorem sub (hf : AffineSlope f) (hg : AffineSlope g) : AffineSlope (fun u => f u - g u) := by
  intro k
  obtain ⟨a,ha⟩ := hf k
  obtain ⟨b,hb⟩ := hg k
  refine ⟨a - b, fun u eq => ?_⟩
  simp only [ha u eq, hb u eq]
  apply jet_eq
  · rfl
  simp only [ss]
  ring

theorem mul (hf : AffineSlope f) (hg : AffineSlope g) : AffineSlope (fun u => f u * g u) := by
  intro k
  obtain ⟨a,ha⟩ := hf k
  obtain ⟨b,hb⟩ := hg k
  refine ⟨a*(g k).val + (f k).val*b, fun u eq => ?_⟩
  simp only [ha u eq, hb u eq]
  apply jet_eq
  · rfl
  simp only [sm]
  ring

theorem div (hf : AffineSlope f) (z : J) : AffineSlope (fun u => f u / z) := by
  intro k
  obtain ⟨a,ha⟩ := hf k
  refine ⟨a/z.val, fun u eq => ?_⟩
  simp only [ha u eq]
  apply jet_eq
  · rfl
  simp only [sqt]
  ring

theorem atan (hf : AffineSlope f) : AffineSlope (fun u => Scalar.atan (f u)) := by
  intro k
  obtain ⟨a,ha⟩ := hf k
  let p := 1 + natPower (f k).val 2
  refine ⟨a/p, fun u eq => ?_⟩
  simp only [ha u eq]
  apply jet_eq
  · rfl
  change ((f k).slope+a*(u.slope-k.slope))/p = (f k).slope/p+a/p*(u.slope-k.slope)
  ring

theorem pick (z : J) (hf : AffineSlope f) (hg : AffineSlope g) :
    AffineSlope (fun u => if !Scalar.lt z u then f u else g u) := by
  intro k
  have same (u : J) (eq : u.val = k.val) : Scalar.lt z u = Scalar.lt z k := by
    change decide (z.val < u.val) = decide (z.val < k.val)
    rw [eq]
  by_cases h : (!Scalar.lt z k) = true
  · obtain ⟨a,ha⟩ := hf k
    refine ⟨a, fun u eq => ?_⟩
    simp only [same u eq, ite_eq_left h, ha u eq]
  · obtain ⟨a,ha⟩ := hg k
    refine ⟨a, fun u eq => ?_⟩
    simp only [same u eq, ite_eq_right h, ha u eq]

theorem carrier (c : Coordinates J) (r w : J) : AffineSlope (phase c r w) := by
  have lo : AffineSlope (phaseInspiral c) := by
    intro k
    exact ⟨(phaseInspiral (liftCoordinates c) (Mixed.unit k)).slope.val,
      fun u e => (phase_low c e).symm⟩
  have mid : AffineSlope (phaseIntermediate c) := by
    intro k
    exact ⟨(phaseIntermediate (liftCoordinates c) (Mixed.unit k)).slope.val,
      fun u e => (phase_mid c e).symm⟩
  have hi : AffineSlope (phaseMR c r w) := by
    intro k
    exact ⟨(phaseMR (liftCoordinates c) (frozen r) (frozen w) (Mixed.unit k)).slope.val,
      fun u e => (phase_high c e r w).symm⟩
  unfold phase
  exact pick _ lo (pick _
    ((mid.add (fixed _)).add ((fixed _).mul (input.sub (fixed _))))
    ((hi.add (fixed _)).add ((fixed _).mul (input.sub (fixed _)))))

end AffineSlope

open AffineSlope in
theorem raw_affine (c : Carrier J) (rd damp : J) :
    AffineSlope (fun u => carrierPhase c u + ringCorrection c rd damp u) := by
  unfold carrierPhase withinCutoff ringCorrection attachedRing
  refine add (pick _ (((carrier c.coords c.rem.rd c.rem.damp).sub (fixed _)
    |>.sub ((fixed _).mul input)).add (fixed _)) (fixed _)) (pick _ (fixed _) ?_)
  exact (fixed _).mul ((((fixed _).mul ((input.sub (fixed _)).div _).atan).sub
    ((input.sub (fixed _)).div _).atan |>.sub (fixed _)).sub ((input.sub (fixed _)).mul (fixed _)))

end
end HMProof
