import KerrSpectrumProof
import CatalogExportProof
import TaylorUnitsProof

/-! Ruiz et al. (0707.4654v3), Eq. 2.8, and the versioned direct-class
positive-frequency time carrier with mirror normalization √2. The delay
acts on each Fourier pole with the same Fourier-minus phase. -/
namespace KerrProof
open WaveformExpression GeneratorProof
open scoped Topology
noncomputable section

structure Oscillator where
  mass : ℝ
  distance : ℝ
  energy : ℝ
  decay : ℝ
  omega : ℝ
  time : ℝ
  onset : ℝ
  freq : ℝ
  projection : ℂ

namespace Oscillator

def env (r : Oscillator) : String → ℂ
  | "mass" => r.mass | "distance" => r.distance | "energy" => r.energy
  | "decay" => r.decay | "omega" => r.omega
  | "time" => r.time | "onset" => r.onset | "f" => r.freq
  | "projectionRe" => r.projection.re | "projectionIm" => r.projection.im
  | "pi" => Real.pi | "i" => Complex.I | _ => 0

def velocity (v : Oscillator) (s : String) :=
  if s = "pi" ∨ s = "i" then (0 : ℂ) else v.env s

def Domain (r : Oscillator) :=
  0 < r.mass ∧ 0 < r.distance ∧ 0 < r.energy ∧ 0 < r.decay

def power (r : Oscillator) :=
  32*Real.pi*r.energy*r.mass*r.decay/(r.decay^2+r.omega^2)

theorem power_pos {r : Oscillator} (h : r.Domain) : 0 < r.power := by
  obtain ⟨hm,_,he,hd⟩ := h
  unfold power
  positivity

def amplitude (r : Oscillator) :=
  Real.sqrt 2 * (Real.sqrt r.power / (r.distance * (3085677581491367*10^7) / 299792458))

def after (r : Oscillator) : ℝ :=
  let u := r.time-r.onset
  r.amplitude * Real.exp (-r.decay*u) *
    (r.projection.re*Real.cos (r.omega*u)-r.projection.im*Real.sin (r.omega*u))

def td (r : Oscillator) := if r.onset ≤ r.time then r.after else 0

def fd (r : Oscillator) : ℂ :=
  let w := 2*Real.pi*r.freq
  r.amplitude * Complex.exp (-Complex.I*w*r.onset) *
    (r.projection/(r.decay+Complex.I*(w-r.omega))+
     star r.projection/(r.decay+Complex.I*(w+r.omega)))/2

end Oscillator

inductive Row where | amplitude | after | before | fourier

def Row.key : Row → String
  | .amplitude => "kerr_pair_amplitude" | .after => "kerr_pair_time"
  | .before => "kerr_pair_time_before" | .fourier => "kerr_pair_fourier"

def Row.expr (r : Row) : Scalar :=
  let bind (name : String) :=
    if name == "amplitude" then KerrDerivatives.pairAmplitude else Scalar.input name
  match r with
  | .amplitude => KerrDerivatives.pairAmplitude
  | .after => (SourceCompositions.causalMode true).1.bind bind
  | .before => (SourceCompositions.causalMode false).1.bind bind
  | .fourier => (SourceCompositions.causalMode true).2.bind bind

def Row.tree (r : Row) := (readScalar r.expr).get (by cases r <;> rfl)

theorem named (r : Row) :
    KerrDerivatives.expressions.getObjVal? r.key = .ok r.tree.json := by cases r <;> rfl

def Row.value (r : Row) (s : Oscillator) : ℂ :=
  match r with
  | .amplitude => s.amplitude | .after => s.after | .before => 0 | .fourier => s.fd

set_option maxHeartbeats 1200000
private theorem energy_domain {s : Oscillator} (h : s.Domain) :
    Row.amplitude.tree.SmoothAt s.env := by
  have hs := Complex.ofReal_mem_slitPlane.mpr (Oscillator.power_pos h)
  have hn : (s.decay:ℂ)^2+(s.omega:ℂ)^2 ≠ 0 := by
    have hd := h.2.2.2
    exact_mod_cast (show 0 < s.decay^2+s.omega^2 by positivity).ne'
  unfold Oscillator.power at hs
  push_cast at hs
  have h2 : (2 : ℂ) ∈ Complex.slitPlane := by
    simp
  conv => arg 2; cbv
  simp [Term.SmoothAt, Term.value, Oscillator.env, h.2.1.ne', hn, hs, h2]

private theorem amplitude_eq {s : Oscillator} (h : s.Domain) :
    Row.amplitude.tree.value s.env = (s.amplitude : ℂ) := by
  have hp := Oscillator.power_pos h
  unfold Oscillator.power at hp
  conv => lhs; arg 2; cbv
  simp [Oscillator.amplitude, Real.sqrt_eq_rpow, Complex.ofReal_cpow hp.le,
    Complex.ofReal_cpow (show (0:ℝ) ≤ 2 by norm_num), Term.value, Oscillator.env, Oscillator.power]

private theorem pole {d : ℝ} (h : 0 < d) (u : ℝ) :
    (d:ℂ) + Complex.I*(u : ℂ) ≠ 0 := by
  intro e
  exact h.ne' (by simpa using congrArg Complex.re e)

theorem row_smooth (r : Row) {s : Oscillator} (h : s.Domain) : r.tree.SmoothAt s.env := by
  have amp := energy_domain h
  cases r with
  | amplitude => exact amp
  | before => trivial
  | after => exact ⟨⟨amp,trivial,trivial,trivial⟩, ⟨trivial,trivial,trivial,trivial⟩, trivial,trivial,trivial,trivial⟩
  | fourier =>
    have lo := pole h.2.2.2 (2*Real.pi*s.freq-s.omega)
    have hi := pole h.2.2.2 (2*Real.pi*s.freq+s.omega)
    push_cast at lo hi
    refine ⟨⟨⟨amp,?_⟩,?_⟩,trivial,by norm_num [Term.value]⟩
    · exact ⟨⟨trivial,⟨trivial,trivial⟩,trivial⟩,trivial⟩
    · exact ⟨⟨⟨trivial,trivial,trivial⟩,⟨trivial,trivial,⟨⟨trivial,trivial⟩,trivial⟩,trivial⟩,lo⟩,
        ⟨trivial,trivial,trivial⟩,⟨trivial,trivial,⟨⟨trivial,trivial⟩,trivial⟩,trivial⟩,hi⟩

/-- Check the signed pole and delay factors on the tree before interpreting
them in ℂ. Reversing the onset sign fails at the constructor equality. -/
private theorem fourier_tree :
    let i := Term.input "i"
    let w := Term.mul (.mul (.int 2) (.input "pi")) (.input "f")
    let p := Term.input "projectionRe"
    let b := Term.mul i (.input "projectionIm")
    let shift := Term.mul (.mul i.neg w) (.input "onset")
    let pole (u : Term) := Term.add (.input "decay") (.mul i u)
    Row.fourier.tree = .div (.mul (.mul Row.amplitude.tree (.exp shift))
      (.add (.div (.add p b) (pole (.sub w (.input "omega"))))
            (.div (.sub p b) (pole (.add w (.input "omega")))))) (.int 2) := by rfl

theorem value_eq (r : Row) {s : Oscillator} (h : s.Domain) :
    r.tree.value s.env = r.value s := by
  have hAmp := amplitude_eq h
  cases r with
  | amplitude => exact hAmp
  | before => change ((0:ℤ) : ℂ) = (0:ℂ); simp
  | after =>
    change Row.amplitude.tree.value s.env * Complex.exp (-(s.decay:ℂ)*(s.time-s.onset)) *
      (s.projection.re*Complex.cos (s.omega*(s.time-s.onset))-
        s.projection.im*Complex.sin (s.omega*(s.time-s.onset))) = _
    simp [hAmp, Row.value, Oscillator.after]
  | fourier =>
    rw [fourier_tree]
    simp only [Term.value, Oscillator.env]
    have plus : (s.projection.re:ℂ) + Complex.I*s.projection.im = s.projection := by
      rw [mul_comm, Complex.re_add_im]
    have minus : (s.projection.re:ℂ) - Complex.I*s.projection.im = star s.projection := by
      apply Complex.ext <;> simp
    rw [plus, minus, hAmp]
    simp [Row.value, Oscillator.fd]

/-- Simultaneous local variations of all physical inputs, including the
two components of the angular projection. -/
theorem carrier_deriv (r : Row) {s : ℝ → Oscillator} {v : String → ℂ} {x : ℝ}
    (inputs : ∀ key, HasDerivAt (fun t => (s t).env key) (v key) x)
    (domain : ∀ᶠ t in 𝓝 x, (s t).Domain) :
    HasDerivAt (fun t => r.value (s t)) (r.tree.slope (s x).env v) x := by
  have hd := DirectionalProof.hasDerivAt_value _ inputs (row_smooth r domain.self_of_nhds)
  exact hd.congr_of_eventuallyEq (domain.mono fun _ h => (value_eq r h).symm)

/-- The eight coordinate programs in the public JSON have the same
physical meaning as the corresponding oscillator derivatives. -/
theorem exported_partial (r : Row) {out : Lean.Json} (ok : WaveformAuthority.exportJson = .ok out)
    {key : String} (hk : key ∈ ["distance","energy"]) {s : ℝ → Oscillator} {x : ℝ}
    (inputs : ∀ k, HasDerivAt (fun t => (s t).env k) (basis key k) x)
    (domain : ∀ᶠ t in 𝓝 x, (s t).Domain) :
    ∃ d, CatalogExportProof.fetch out r.key key = .ok d ∧
      ∀ z, Eval (s x).env d z ↔ HasDerivAt (fun t => r.value (s t)) z x := by
  have requested : (r.key,["distance","energy"]) ∈ KerrDerivatives.requests := by cases r <;> decide
  obtain ⟨d, hd, eval⟩ := derivative_sound r.tree key _ (row_smooth r domain.self_of_nhds)
  have der := carrier_deriv r inputs domain
  refine ⟨d,CatalogExportProof.partial_export ok .kerr requested hk (named r) hd,fun z => ⟨?_,?_⟩⟩
  · intro e
    rw [DirectionalProof.eval_unique e eval]
    exact der
  · intro e
    rw [e.unique der]
    exact eval

end
end KerrProof
