import KerrCarrierProof
import KerrAngleProof

/-! The physical 220 ringdown in the time and Fourier domains. The
observer and the source may move simultaneously, subject to a fixed
truncation, a continuous simple root and a fixed causal branch. -/
namespace KerrProof
open GeneratorProof WaveformExpression TaylorUnitsProof
open scoped Topology
noncomputable section

inductive Channel where | plus | cross

variable {n : ℕ}

private theorem first {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {z : ℝ → E × F} {v : E × F} {x : ℝ} (h : HasDerivAt z v x) :
    HasDerivAt (fun t => (z t).1) v.1 x :=
  (ContinuousLinearMap.fst ℝ E F).hasFDerivAt.comp_hasDerivAt x h

private theorem second {E F : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {z : ℝ → E × F} {v : E × F} {x : ℝ} (h : HasDerivAt z v x) :
    HasDerivAt (fun t => (z t).2) v.2 x :=
  (ContinuousLinearMap.snd ℝ E F).hasFDerivAt.comp_hasDerivAt x h

private theorem realPart {z : ℝ → ℂ} {v : ℂ} {x : ℝ} (h : HasDerivAt z v x) :
    HasDerivAt (fun t => (z t).re) v.re x := Complex.reCLM.hasFDerivAt.comp_hasDerivAt x h

private theorem imagPart {z : ℝ → ℂ} {v : ℂ} {x : ℝ} (h : HasDerivAt z v x) :
    HasDerivAt (fun t => (z t).im) v.im x := Complex.imCLM.hasFDerivAt.comp_hasDerivAt x h

def expansion (n : ℕ) (u : Scalar) :=
  (((List.range (n+2-1)).map (·+2)).map fun l =>
    coefficient l * DetectorAuthority.spherical22Basis l u (.input "phi")).foldl (·+·) 0

def projection (n : ℕ) (c : Channel) : Scalar :=
  let p := expansion n (.input "theta")
  let m := expansion n (.input "pi" - .input "theta")
  match c with | .plus => (p+m)/2 | .cross => (p-m)/(2* .input "i")

/-- The projected fields of angular220 are independent of its auxiliary
eigenvalue and norm arguments. The coupled constraints impose these
separately, at the same normalized eigenvector. -/
theorem projection_eq (n : ℕ) (a eigenvalue : Scalar) (normSq : Scalar → Scalar) :
    (DetectorAuthority.angular220 (n+2) a eigenvalue (.input "theta") (.input "phi") coefficient normSq).2.2 =
      (projection n .plus,projection n .cross) := by rfl

def angleEnv (s : Spectrum n) (θ φ : ℝ) (key : String) : ℂ :=
  if key = "theta" then θ else if key = "phi" then φ
  else if key = "i" then Complex.I else if key = "pi" then Real.pi else coeff s key

/-- Every Wigner term and both mirror channels have valid smooth
expressions at every real angle, including a zero of a basis function. -/
theorem projection_regular (c : Channel) (s : Spectrum n) (θ φ : ℝ) :
    RegularRow (projection n c) (angleEnv s θ φ) := by
  let ρ := angleEnv s θ φ
  have smooth (u : Scalar) (hu : RegularRow u ρ) : RegularRow (expansion n u) ρ := by
    apply RegularRow.sum _ _ (RegularRow.nat 0)
    intro a mem
    obtain ⟨l,_,rfl⟩ := List.mem_map.mp mem
    exact (RegularRow.input _).mul (basis_regular rfl hu (RegularRow.input _) l 2)
  have pos := smooth (.input "theta") (RegularRow.input _)
  have neg := smooth (.input "pi" - .input "theta") ((RegularRow.input _).sub (RegularRow.input _))
  cases c with
  | plus => exact (pos.add neg).divNat (show 0 < 2 by decide)
  | cross =>
    exact (pos.sub neg).div ((RegularRow.nat 2).mul (RegularRow.input "i"))
      (by change ((2:ℤ):ℂ)*Complex.I ≠ 0; simp)

def angleVel (v : Spectrum n) (dθ dφ : ℝ) (key : String) : ℂ :=
  if key = "i" ∨ key = "pi" then 0 else angleEnv v dθ dφ key

def projected (c : Channel) (s : Spectrum n) (θ φ : ℝ) : ℂ :=
  (decode (projection n c)).value (angleEnv s θ φ)

def angleSlope (c : Channel) (s v : Spectrum n) (θ φ dθ dφ : ℝ) : ℂ :=
  (decode (projection n c)).slope (angleEnv s θ φ) (angleVel v dθ dφ)

theorem projection_deriv {s : ℝ → Spectrum n} {θ φ : ℝ → ℝ} {x dθ dφ : ℝ}
    {v : Spectrum n} (c : Channel)
    (hs : HasDerivAt s v x) (ht : HasDerivAt θ dθ x) (hp : HasDerivAt φ dφ x) :
    HasDerivAt (fun t => projected c (s t) (θ t) (φ t))
      (angleSlope c (s x) v (θ x) (φ x) dθ dφ) x := by
  have inputs : ∀ key, HasDerivAt (fun t => angleEnv (s t) (θ t) (φ t) key)
      (angleVel v dθ dφ key) x := by
    intro key
    by_cases h : key = "i" ∨ key = "pi"
    · rcases h with rfl | rfl <;> exact hasDerivAt_const x _
    unfold angleVel angleEnv coeff
    simp only [h, ↓reduceIte]
    split_ifs <;> first | exact ht.ofReal_comp | exact hp.ofReal_comp |
      exact hasDerivAt_pi.mp (second (second hs)) _ | exact hasDerivAt_const x _ | tauto
  exact DirectionalProof.hasDerivAt_value _ inputs (projection_regular c (s x) (θ x) (φ x)).2

structure Observer where
  finalMass : ℝ
  distance : ℝ
  energy : ℝ
  theta : ℝ
  phi : ℝ
  time : ℝ
  onset : ℝ
  freq : ℝ

def mode (c : Channel) (s : Spectrum n) (o : Observer) : Oscillator :=
  let m := o.finalMass * solarMassSeconds
  ⟨m, o.distance, o.energy, -s.1.im/m, s.1.re/m, o.time, o.onset, o.freq,
    projected c s o.theta o.phi⟩

def tangent (c : Channel) (s v : Spectrum n) (o d : Observer) : Oscillator :=
  let m := o.finalMass * solarMassSeconds
  let dm := d.finalMass * solarMassSeconds
  ⟨dm, d.distance, d.energy, (-v.1.im*m - (-s.1.im)*dm)/m^2, (v.1.re*m-s.1.re*dm)/m^2,
    d.time, d.onset, d.freq, angleSlope c s v o.theta o.phi d.theta d.phi⟩

structure Motion (o : ℝ → Observer) (d : Observer) (x : ℝ) : Prop where
  mass : HasDerivAt (fun t => (o t).finalMass) d.finalMass x
  distance : HasDerivAt (fun t => (o t).distance) d.distance x
  energy : HasDerivAt (fun t => (o t).energy) d.energy x
  theta : HasDerivAt (fun t => (o t).theta) d.theta x
  phi : HasDerivAt (fun t => (o t).phi) d.phi x
  time : HasDerivAt (fun t => (o t).time) d.time x
  onset : HasDerivAt (fun t => (o t).onset) d.onset x
  freq : HasDerivAt (fun t => (o t).freq) d.freq x

structure Physical (s : Spectrum n) (o : Observer) : Prop where
  mass : 0 < o.finalMass
  distance : 0 < o.distance
  energy : 0 < o.energy
  frequency : 0 < s.1.re
  damping : s.1.im < 0

variable {s : ℝ → Spectrum n} {o : ℝ → Observer} {v : Spectrum n} {d : Observer} {x : ℝ}

private theorem positive_mass {o : Observer} (h : 0 < o.finalMass) :
    0 < o.finalMass * solarMassSeconds := by
  unfold solarMassSeconds
  positivity

theorem mode_domain (c : Channel) (hs : HasDerivAt s v x) (ho : Motion o d x)
    (p : Physical (s x) (o x)) :
    ∀ᶠ t in 𝓝 x, (mode c (s t) (o t)).Domain := by
  filter_upwards [ho.mass.continuousAt.eventually (lt_mem_nhds p.mass),
    ho.distance.continuousAt.eventually (lt_mem_nhds p.distance),
    ho.energy.continuousAt.eventually (lt_mem_nhds p.energy),
    (imagPart (first hs)).continuousAt.eventually (gt_mem_nhds p.damping)] with t hm hd he hl
  have m := positive_mass (o := o t) hm
  exact ⟨m,hd,he,div_pos (neg_pos.mpr hl) m⟩

theorem mode_inputs (c : Channel) (hs : HasDerivAt s v x) (ho : Motion o d x)
    (p : Physical (s x) (o x)) (key : String) :
    HasDerivAt (fun t => (mode c (s t) (o t)).env key)
      ((tangent c (s x) v (o x) d).velocity key) x := by
  have dm := ho.mass.mul_const solarMassSeconds
  have hm := (positive_mass (o := o x) p.mass).ne'
  have hf := (realPart (first hs)).div dm hm
  have hl := (imagPart (first hs)).neg.div dm hm
  have hp := projection_deriv c hs ho.theta ho.phi
  by_cases pi : key = "pi"
  · subst key; exact hasDerivAt_const x _
  by_cases i : key = "i"
  · subst key; exact hasDerivAt_const x _
  simp only [Oscillator.velocity, pi, i, or_self, ↓reduceIte]
  unfold Oscillator.env
  split <;> first
    | exact dm.ofReal_comp
    | exact ho.distance.ofReal_comp
    | exact ho.energy.ofReal_comp
    | exact hl.ofReal_comp
    | exact hf.ofReal_comp
    | exact ho.time.ofReal_comp
    | exact ho.onset.ofReal_comp
    | exact ho.freq.ofReal_comp
    | exact (realPart hp).ofReal_comp
    | exact (imagPart hp).ofReal_comp
    | exact hasDerivAt_const x _
    | contradiction

/-- The physical projection of a single QNM into either polarization. -/
def timeStrain (c : Channel) (s : Spectrum n) (o : Observer) := (mode c s o).td
def frequencyStrain (c : Channel) (s : Spectrum n) (o : Observer) := (mode c s o).fd

def slope (r : Row) (c : Channel) (s v : Spectrum n) (o d : Observer) :=
  r.tree.slope (mode c s o).env (tangent c s v o d).velocity

def timeSlope (c : Channel) (s v : Spectrum n) (o d : Observer) :=
  if o.onset ≤ o.time then (slope .after c s v o d).re else 0

theorem frequency_deriv (c : Channel) (hs : HasDerivAt s v x) (ho : Motion o d x)
    (p : Physical (s x) (o x)) :
    HasDerivAt (fun t => frequencyStrain c (s t) (o t))
      (slope .fourier c (s x) v (o x) d) x :=
  carrier_deriv .fourier (mode_inputs c hs ho p) (mode_domain c hs ho p)

/-- A causal branch may include the onset when time and onset move
together. A crossing of the step has no such neighborhood. -/
def StableTime (o : ℝ → Observer) (x : ℝ) :=
  ∀ᶠ t in 𝓝 x, (o t).onset ≤ (o t).time ↔ (o x).onset ≤ (o x).time

theorem stable_of_ne (ho : Motion o d x) (hne : (o x).time ≠ (o x).onset) :
    StableTime o x := by
  rcases lt_or_gt_of_ne hne with h | h
  · filter_upwards [ho.time.continuousAt.eventually_lt ho.onset.continuousAt h] with t ht
    exact iff_of_false (not_le.mpr ht) (not_le.mpr h)
  · filter_upwards [ho.onset.continuousAt.eventually_lt ho.time.continuousAt h] with t ht
    exact iff_of_true ht.le h.le

theorem time_deriv (c : Channel) (hs : HasDerivAt s v x) (ho : Motion o d x)
    (p : Physical (s x) (o x)) (branch : StableTime o x) :
    HasDerivAt (fun t => timeStrain c (s t) (o t)) (timeSlope c (s x) v (o x) d) x := by
  unfold timeSlope
  split
  · rename_i h
    have ha := realPart (carrier_deriv .after (mode_inputs c hs ho p) (mode_domain c hs ho p))
    apply ha.congr_of_eventuallyEq
    filter_upwards [branch] with t ht
    simp [timeStrain, Oscillator.td, Row.value, mode, ht.mpr h]
  · rename_i h
    apply (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [branch] with t ht
    simp [timeStrain, Oscillator.td, mode, mt ht.mp h]

/-- Both polarizations, with the QNM frequency, angular eigenvalue and
all spherical coefficients varying according to the same coupled linear
solve. Causality restricts only the time-domain part. -/
theorem strain_parameters {depth : ℕ} {z : ℝ → State n} {da : ℝ}
    {solve : Equations n →L[ℝ] State n}
    (h : Branch depth z x solve) (spin : HasDerivAt (fun t => (z t).1) da x)
    (ho : Motion o d x) (p : Physical (z x).2 (o x)) :
    let w := (solve (da,0)).2
    ∀ c, HasDerivAt (fun t => frequencyStrain c (z t).2 (o t))
      (slope .fourier c (z x).2 w (o x) d) x ∧
      (StableTime o x → HasDerivAt (fun t => timeStrain c (z t).2 (o t))
        (timeSlope c (z x).2 w (o x) d) x) := by
  have hs := second (spectrum_deriv h spin)
  exact fun c => ⟨frequency_deriv c hs ho p, time_deriv c hs ho p⟩

end
end KerrProof
